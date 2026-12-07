import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
import os
from datetime import datetime

class MutualInhibitionDecision:
    def __init__(self, w_plus=0.20, w_minus=0.45, I0=0.22,
                 tau=0.18, theta=0.38, noise_amp=0.11,
                 a=2.8, b=0.38):
        self.w_plus = w_plus
        self.w_minus = w_minus
        self.I0 = I0
        self.tau = tau
        self.theta = theta
        self.noise_amp = noise_amp
        self.a = a
        self.b = b

    def f(self, x):
        return 1.0 / (1.0 + np.exp(-self.a * (x - self.b)))

    def simulate_trial(self, evidence=0.0, max_time=6.0, dt=0.002):
        EA = 0.18 + 0.04 * np.random.randn()
        EB = 0.18 + 0.04 * np.random.randn()
        t = 0.0

        while t < max_time:
            IA = self.I0 + evidence
            IB = self.I0 - evidence

            dEA = (-EA + self.f(self.w_plus*EA - self.w_minus*EB + IA)) / self.tau
            dEB = (-EB + self.f(self.w_plus*EB - self.w_minus*EA + IB)) / self.tau

            EA += dEA*dt + self.noise_amp*np.sqrt(dt)*np.random.randn()
            EB += dEB*dt + self.noise_amp*np.sqrt(dt)*np.random.randn()
            EA = np.clip(EA, 0, 1)
            EB = np.clip(EB, 0, 1)
            t += dt

            if EA >= self.theta or EB >= self.theta:
                break

        if EA >= self.theta and EA >= EB:
            choice = 0
            conf = EA - EB
            correct = evidence > 0 if evidence != 0 else (np.random.rand() > 0.5)
            return 0, t, abs(conf), correct
        elif EB >= self.theta:
            choice = 1
            conf = EB - EA
            correct = evidence < 0 if evidence != 0 else (np.random.rand() > 0.5)
            return 1, t, abs(conf), correct
        else:
            return None, max_time, 0.0, False


def run_experiment(n_trials=350, save_folder="Decision_Final"):
    evidence_levels = np.array([-0.07, -0.05, -0.03, -0.015, 0.0, 0.015, 0.03, 0.05, 0.07])
    w_minus_values = [0.28, 0.48, 0.72]

    os.makedirs(save_folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    records = []

    print("="*60)
    print("Final version – Speed-Accuracy & Confidence")
    print("="*60)

    for w_m in w_minus_values:
        print(f"\n>>> w_minus = {w_m}")
        model = MutualInhibitionDecision(w_minus=w_m, noise_amp=0.115)

        for ev in tqdm(evidence_levels, desc=f"w-={w_m}"):
            rts, confs, accs = [], [], []
            for _ in range(n_trials):
                res = model.simulate_trial(evidence=ev)
                if res[0] is not None:
                    _, rt, conf, correct = res
                    rts.append(rt)
                    confs.append(conf)
                    accs.append(float(correct))

            if len(rts) > 25:
                records.append({
                    "w_minus": w_m,
                    "evidence": ev,
                    "mean_rt": np.mean(rts),
                    "accuracy": np.mean(accs),
                    "mean_confidence": np.mean(confs),
                    "n_decisions": len(rts)
                })

    df = pd.DataFrame(records)
    csv_path = os.path.join(save_folder, f"final_results_{timestamp}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for i, w_m in enumerate(w_minus_values):
        sub = df[df.w_minus == w_m]
        c = colors[i]
        axes[0].plot(sub.evidence, sub.accuracy, "o-", color=c, lw=2.2, label=f"$w_-={w_m}$")
        axes[1].plot(sub.evidence, sub.mean_rt, "o-", color=c, lw=2.2, label=f"$w_-={w_m}$")
        axes[2].plot(sub.evidence, sub.mean_confidence, "o-", color=c, lw=2.2, label=f"$w_-={w_m}$")

    axes[0].set_title("Psychometric Curve")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.4, 1.05)
    axes[0].axhline(0.5, ls="--", color="gray", alpha=0.6)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Speed")
    axes[1].set_ylabel("Mean Reaction Time")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("Decision Confidence")
    axes[2].set_ylabel("Mean Confidence")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    for ax in axes:
        ax.set_xlabel("Evidence strength")

    plt.suptitle("Speed-Accuracy Tradeoff and Decision Confidence\nMutual Inhibition Model", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, f"final_plots_{timestamp}.png"), dpi=300, bbox_inches="tight")
    plt.show()

    return df


if __name__ == "__main__":
    df = run_experiment(n_trials=320)
    print(df)