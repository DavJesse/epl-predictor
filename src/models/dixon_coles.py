"""Time-decayed Dixon-Coles bivariate Poisson model for EPL match scorelines & 1X2 probabilities.

Reference:
    Dixon, M. J., & Coles, S. G. (1997). Modelling Association Football Scores and
    Inefficiencies in the Football Betting Market. Journal of the Royal Statistical Society.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson

from src.config import COVID_NO_FANS_END, COVID_NO_FANS_START

_COVID_START_TS = pd.Timestamp(COVID_NO_FANS_START)
_COVID_END_TS = pd.Timestamp(COVID_NO_FANS_END)


def _tau_matrix(
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    lam: np.ndarray,
    mu: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Compute Dixon-Coles low-score correlation adjustment tau(x, y; lam, mu, rho)."""
    tau = np.ones_like(lam, dtype=float)
    m00 = (home_goals == 0) & (away_goals == 0)
    m01 = (home_goals == 0) & (away_goals == 1)
    m10 = (home_goals == 1) & (away_goals == 0)
    m11 = (home_goals == 1) & (away_goals == 1)

    tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
    tau[m01] = 1.0 + lam[m01] * rho
    tau[m10] = 1.0 + mu[m10] * rho
    tau[m11] = 1.0 - rho
    return tau


class DixonColesModel:
    """Regularized, time-decayed Dixon-Coles Poisson goal model (100% JSON-serializable)."""

    def __init__(
        self,
        xi: float = 0.0018,
        l2_reg: float = 0.05,
        max_goals: int = 8,
    ) -> None:
        self.xi = float(xi)
        self.l2_reg = float(l2_reg)
        self.max_goals = int(max_goals)

        self.attack: dict[str, float] = {}
        self.defense: dict[str, float] = {}
        self.home_adv: float = 0.25
        self.intercept: float = 0.20
        self.rho: float = -0.05
        self.promoted_attack: float = -0.25
        self.promoted_defense: float = 0.25
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame, ref_date: pd.Timestamp | None = None) -> "DixonColesModel":
        """Fit attack/defense parameters, home advantage, and rho via penalized MLE."""
        if df.empty:
            raise ValueError("Cannot fit DixonColesModel on an empty DataFrame.")

        dates = pd.to_datetime(df["Date"])
        anchor = pd.Timestamp(ref_date) if ref_date is not None else dates.max()
        age_days = np.maximum((anchor - dates).dt.days.to_numpy(dtype=float), 0.0)
        weights = np.exp(-self.xi * age_days)
        # Normalize weights to mean 1.0 so l2_reg scales consistently across sample sizes
        weights = weights / np.mean(weights)

        teams = sorted(set(df["HomeTeam"].astype(str)) | set(df["AwayTeam"].astype(str)))
        team_to_idx = {t: i for i, t in enumerate(teams)}
        n_teams = len(teams)

        h_idx = df["HomeTeam"].astype(str).map(team_to_idx).to_numpy(dtype=int)
        a_idx = df["AwayTeam"].astype(str).map(team_to_idx).to_numpy(dtype=int)
        hg = df["FTHG"].to_numpy(dtype=int)
        ag = df["FTAG"].to_numpy(dtype=int)
        no_fans = ((dates >= _COVID_START_TS) & (dates <= _COVID_END_TS)).to_numpy(dtype=float)
        has_fans = 1.0 - no_fans

        # Constant log(x!) + log(y!) term omitted from optimization (does not affect gradients)
        log_fact_const = gammaln(hg + 1.0) + gammaln(ag + 1.0)

        m00 = (hg == 0) & (ag == 0)
        m01 = (hg == 0) & (ag == 1)
        m10 = (hg == 1) & (ag == 0)
        m11 = (hg == 1) & (ag == 1)

        # Parameter vector: [attack (n_teams), defense (n_teams), home_adv, intercept, rho]
        x0 = np.zeros(2 * n_teams + 3, dtype=float)
        x0[2 * n_teams] = 0.25      # home_adv
        x0[2 * n_teams + 1] = 0.20  # intercept (exp(0.20) ~ 1.22 goals)
        x0[2 * n_teams + 2] = -0.05 # rho

        bounds = [(-2.5, 2.5)] * (2 * n_teams) + [(-0.5, 1.0), (-1.0, 1.5), (-0.25, 0.25)]
        reg = self.l2_reg
        n_matches = float(len(df))

        def neg_log_lik_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            atk = params[:n_teams]
            dfn = params[n_teams : 2 * n_teams]
            gamma = params[2 * n_teams]
            c0 = params[2 * n_teams + 1]
            rho = params[2 * n_teams + 2]

            log_lam = np.clip(atk[h_idx] + dfn[a_idx] + gamma * has_fans + c0, -5.0, 3.0)
            log_mu = np.clip(atk[a_idx] + dfn[h_idx] + c0, -5.0, 3.0)
            lam = np.exp(log_lam)
            mu = np.exp(log_mu)

            tau = _tau_matrix(hg, ag, lam, mu, rho)
            if np.any(tau <= 1e-6):
                return 1e12, np.zeros_like(params)

            # Negative weighted log-likelihood + L2 penalty on attack/defense
            nll_terms = (lam - hg * log_lam) + (mu - ag * log_mu) + log_fact_const - np.log(tau)
            loss = float(np.sum(weights * nll_terms)) / n_matches
            loss += 0.5 * reg * float(np.sum(atk * atk) + np.sum(dfn * dfn)) / n_teams

            # Exact analytical gradients w.r.t. log_lam, log_mu, rho
            d_log_lam = lam - hg
            d_log_mu = mu - ag
            d_rho = np.zeros_like(lam)

            # Contribution of -log(tau)
            inv_tau = 1.0 / tau
            # (0,0): tau = 1 - lam * mu * rho
            d_log_lam[m00] += (lam[m00] * mu[m00] * rho) * inv_tau[m00]
            d_log_mu[m00] += (lam[m00] * mu[m00] * rho) * inv_tau[m00]
            d_rho[m00] = (lam[m00] * mu[m00]) * inv_tau[m00]
            # (0,1): tau = 1 + lam * rho
            d_log_lam[m01] -= (lam[m01] * rho) * inv_tau[m01]
            d_rho[m01] = -lam[m01] * inv_tau[m01]
            # (1,0): tau = 1 + mu * rho
            d_log_mu[m10] -= (mu[m10] * rho) * inv_tau[m10]
            d_rho[m10] = -mu[m10] * inv_tau[m10]
            # (1,1): tau = 1 - rho
            d_rho[m11] = inv_tau[m11]

            w_scale = weights / n_matches
            w_d_log_lam = w_scale * d_log_lam
            w_d_log_mu = w_scale * d_log_mu

            grad = np.zeros_like(params)
            # Attack gradients
            np.add.at(grad[:n_teams], h_idx, w_d_log_lam)
            np.add.at(grad[:n_teams], a_idx, w_d_log_mu)
            grad[:n_teams] += (reg / n_teams) * atk
            # Defense gradients
            np.add.at(grad[n_teams : 2 * n_teams], a_idx, w_d_log_lam)
            np.add.at(grad[n_teams : 2 * n_teams], h_idx, w_d_log_mu)
            grad[n_teams : 2 * n_teams] += (reg / n_teams) * dfn
            # Scalar parameter gradients
            grad[2 * n_teams] = float(np.sum(w_d_log_lam * has_fans))
            grad[2 * n_teams + 1] = float(np.sum(w_d_log_lam + w_d_log_mu))
            grad[2 * n_teams + 2] = float(np.sum(w_scale * d_rho))

            return loss, grad

        res = minimize(
            neg_log_lik_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 400, "ftol": 1e-9},
        )

        params = res.x
        atk = params[:n_teams]
        dfn = params[n_teams : 2 * n_teams]

        # Center attack/defense around zero and fold shifts into intercept for interpretability
        atk_mean = float(np.mean(atk))
        dfn_mean = float(np.mean(dfn))
        atk = atk - atk_mean
        dfn = dfn - dfn_mean

        self.attack = {t: float(atk[i]) for i, t in enumerate(teams)}
        self.defense = {t: float(dfn[i]) for i, t in enumerate(teams)}
        self.home_adv = float(params[2 * n_teams])
        self.intercept = float(params[2 * n_teams + 1] + atk_mean + dfn_mean)
        self.rho = float(params[2 * n_teams + 2])

        # Promoted/unseen teams get realistic lower-quartile attack and upper-quartile defense (more goals conceded)
        self.promoted_attack = float(np.percentile(atk, 20))
        self.promoted_defense = float(np.percentile(dfn, 80))
        self.is_fitted = True
        return self

    def expected_goals(
        self,
        home_team: str,
        away_team: str,
        no_fans: bool = False,
    ) -> tuple[float, float]:
        """Return expected (home_goals, away_goals) rates (lambda, mu)."""
        if not self.is_fitted:
            raise RuntimeError("DixonColesModel must be fitted before prediction.")

        h_atk = self.attack.get(home_team, self.promoted_attack)
        h_dfn = self.defense.get(home_team, self.promoted_defense)
        a_atk = self.attack.get(away_team, self.promoted_attack)
        a_dfn = self.defense.get(away_team, self.promoted_defense)

        gamma = 0.0 if no_fans else self.home_adv
        lam = float(np.exp(np.clip(h_atk + a_dfn + gamma + self.intercept, -4.0, 2.5)))
        mu = float(np.exp(np.clip(a_atk + h_dfn + self.intercept, -4.0, 2.5)))
        return lam, mu

    def scoreline_matrix(
        self,
        home_team: str,
        away_team: str,
        no_fans: bool = False,
    ) -> np.ndarray:
        """Compute (max_goals+1, max_goals+1) scoreline probability matrix."""
        lam, mu = self.expected_goals(home_team, away_team, no_fans=no_fans)
        goals = np.arange(self.max_goals + 1)
        p_home = poisson.pmf(goals, lam)
        p_away = poisson.pmf(goals, mu)
        mat = np.outer(p_home, p_away)

        # Apply Dixon-Coles low-score correlation adjustments safely
        mat[0, 0] *= max(1.0 - lam * mu * self.rho, 1e-6)
        mat[0, 1] *= max(1.0 + lam * self.rho, 1e-6)
        mat[1, 0] *= max(1.0 + mu * self.rho, 1e-6)
        mat[1, 1] *= max(1.0 - self.rho, 1e-6)

        total = float(mat.sum())
        return mat / total if total > 0 else mat

    def predict_match_details(
        self,
        home_team: str,
        away_team: str,
        no_fans: bool = False,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Return full probabilistic forecast: [A, D, H], expected goals, Over 2.5, BTTS, top scorelines."""
        lam, mu = self.expected_goals(home_team, away_team, no_fans=no_fans)
        mat = self.scoreline_matrix(home_team, away_team, no_fans=no_fans)

        p_home_win = float(np.sum(np.tril(mat, k=-1)))
        p_draw = float(np.sum(np.diag(mat)))
        p_away_win = float(np.sum(np.triu(mat, k=1)))

        # Canonical order: ['A', 'D', 'H']
        probs = np.array([p_away_win, p_draw, p_home_win], dtype=float)
        probs = probs / probs.sum()

        # Over 2.5 & Both Teams To Score (BTTS)
        g_h, g_a = np.indices(mat.shape)
        p_over_25 = float(np.sum(mat[(g_h + g_a) >= 3]))
        p_btts = float(np.sum(mat[(g_h >= 1) & (g_a >= 1)]))

        # Top-k most likely exact scorelines
        flat_idx = np.argsort(mat.ravel())[::-1][:top_k]
        top_scores = [
            {
                "home_goals": int(idx // mat.shape[1]),
                "away_goals": int(idx % mat.shape[1]),
                "prob": float(mat.ravel()[idx]),
            }
            for idx in flat_idx
        ]

        return {
            "probs_adh": probs,
            "expected_home_goals": lam,
            "expected_away_goals": mu,
            "over_2_5": p_over_25,
            "btts": p_btts,
            "top_scorelines": top_scores,
        }

    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        """Predict [P(A), P(D), P(H)] for every row in a DataFrame."""
        dates = pd.to_datetime(df["Date"])
        no_fans_arr = ((dates >= _COVID_START_TS) & (dates <= _COVID_END_TS)).to_numpy()
        out = np.zeros((len(df), 3), dtype=float)
        for i, (_, row) in enumerate(df.iterrows()):
            details = self.predict_match_details(
                str(row["HomeTeam"]),
                str(row["AwayTeam"]),
                no_fans=bool(no_fans_arr[i]),
            )
            out[i] = details["probs_adh"]
        return out

    def predict_walk_forward_full(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        refit_interval_days: int = 28,
    ) -> dict[str, np.ndarray]:
        """Predict 1X2, Over 2.5, and BTTS chronologically, refitting strictly on past dates."""
        test_sorted = test_df.copy()
        test_dates = pd.to_datetime(test_sorted["Date"])
        order = np.argsort(test_dates.to_numpy(), kind="mergesort")

        n = len(test_sorted)
        preds_adh = np.zeros((n, 3), dtype=float)
        preds_over_25 = np.zeros(n, dtype=float)
        preds_btts = np.zeros(n, dtype=float)

        last_fit_date: pd.Timestamp | None = None
        history_frames: list[pd.DataFrame] = [train_df]
        pending_rows: list[int] = []

        for orig_i in order:
            row = test_sorted.iloc[orig_i]
            match_date = pd.Timestamp(row["Date"])

            if last_fit_date is None or (match_date - last_fit_date).days >= refit_interval_days:
                if pending_rows:
                    # Only include strictly earlier dates to guarantee zero same-day leakage
                    completed = test_sorted.iloc[pending_rows]
                    past_only = completed[pd.to_datetime(completed["Date"]) < match_date]
                    if not past_only.empty:
                        history_frames.append(past_only)
                    pending_rows = [
                        orig_j
                        for orig_j in pending_rows
                        if pd.Timestamp(test_sorted.iloc[orig_j]["Date"]) >= match_date
                    ]
                fit_df = pd.concat(history_frames, ignore_index=True)
                self.fit(fit_df, ref_date=match_date)
                last_fit_date = match_date

            no_fans = _COVID_START_TS <= match_date <= _COVID_END_TS
            details = self.predict_match_details(
                str(row["HomeTeam"]),
                str(row["AwayTeam"]),
                no_fans=no_fans,
            )
            preds_adh[orig_i] = details["probs_adh"]
            preds_over_25[orig_i] = details["over_2_5"]
            preds_btts[orig_i] = details["btts"]
            pending_rows.append(orig_i)

        return {
            "probs_adh": preds_adh,
            "over_2_5": preds_over_25,
            "btts": preds_btts,
        }

    def predict_walk_forward(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        refit_interval_days: int = 28,
    ) -> np.ndarray:
        """Predict test_df chronologically, periodically refitting on strictly past matches only."""
        return self.predict_walk_forward_full(
            train_df=train_df,
            test_df=test_df,
            refit_interval_days=refit_interval_days,
        )["probs_adh"]

    def to_dict(self) -> dict[str, Any]:
        """Serialize model parameters to a pure JSON-compatible dictionary."""
        return {
            "xi": self.xi,
            "l2_reg": self.l2_reg,
            "max_goals": self.max_goals,
            "attack": self.attack,
            "defense": self.defense,
            "home_adv": self.home_adv,
            "intercept": self.intercept,
            "rho": self.rho,
            "promoted_attack": self.promoted_attack,
            "promoted_defense": self.promoted_defense,
            "is_fitted": self.is_fitted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DixonColesModel":
        """Reconstruct a fitted DixonColesModel from a JSON dictionary."""
        model = cls(
            xi=float(data["xi"]),
            l2_reg=float(data["l2_reg"]),
            max_goals=int(data["max_goals"]),
        )
        model.attack = {str(k): float(v) for k, v in data["attack"].items()}
        model.defense = {str(k): float(v) for k, v in data["defense"].items()}
        model.home_adv = float(data["home_adv"])
        model.intercept = float(data["intercept"])
        model.rho = float(data["rho"])
        model.promoted_attack = float(data["promoted_attack"])
        model.promoted_defense = float(data["promoted_defense"])
        model.is_fitted = bool(data.get("is_fitted", True))
        return model
