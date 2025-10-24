from __future__ import annotations
import numpy as np

class PPO:
    """Tiny PPO implementation on top of numpy; for research demo only."""
    def __init__(self, obs_dim, act_dim, cfg):
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.gamma = cfg.get("gamma", 0.99)
        self.lam = cfg.get("gae_lambda", 0.95)
        self.clip = cfg.get("clip_ratio", 0.2)
        self.entropy_coef = cfg.get("entropy_coef", 0.01)
        self.vf_coef = cfg.get("vf_coef", 0.5)
        self.lr = cfg.get("policy_lr", 3e-4)
        self.seed = cfg.get("seed", 0)
        rng = np.random.default_rng(self.seed)
        # simple policy: softmax(Wx + b)
        self.W = rng.normal(scale=0.1, size=(act_dim, obs_dim))
        self.b = np.zeros(act_dim)
        self.Vw = rng.normal(scale=0.1, size=(obs_dim,))
        self.Vb = 0.0

    def _policy_logits(self, obs):
        return self.W @ obs + self.b

    def _policy(self, obs, mask=None):
        z = self._policy_logits(obs)
        if mask is not None:
            z = z.copy()
            z[~mask] = -1e9
        e = np.exp(z - np.max(z))
        p = e / (e.sum() + 1e-8)
        return p

    def act(self, obs, mask):
        p = self._policy(obs, mask)
        a = np.random.choice(len(p), p=p)
        logp = np.log(p[a] + 1e-8)
        v = obs @ self.Vw + self.Vb
        return a, logp, v

    def _advantage(self, rewards, values, dones):
        adv = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + (1 - dones[t]) * self.gamma * (values[t+1] if t+1 < len(values) else 0.0) - values[t]
            gae = delta + (1 - dones[t]) * self.gamma * self.lam * gae
            adv[t] = gae
        return adv

    def update(self, obs_buf, act_buf, logp_buf, ret_buf, val_buf, adv_buf, mask_buf, iters=10, batch=256):
        n = len(obs_buf)
        idx = np.arange(n)
        for _ in range(iters):
            np.random.shuffle(idx)
            for i in range(0, n, batch):
                j = idx[i:i+batch]
                if len(j) == 0: continue
                O = np.stack([obs_buf[k] for k in j])
                A = np.array([act_buf[k] for k in j])
                old_logp = np.array([logp_buf[k] for k in j])
                ADV = np.array([adv_buf[k] for k in j])

                # policy gradient step (very simplified)
                logits = O @ self.W.T + self.b
                # softmax
                logits = logits - logits.max(axis=1, keepdims=True)
                P = np.exp(logits); P = P / (P.sum(axis=1, keepdims=True) + 1e-8)
                logP = np.log(P[np.arange(len(j)), A] + 1e-8)
                ratio = np.exp(logP - old_logp)
                clipped = np.clip(ratio, 1.0 - self.clip, 1.0 + self.clip) * ADV
                loss_pi = -np.mean(np.minimum(ratio * ADV, clipped))

                # entropy bonus
                entropy = -np.mean((P * np.log(P + 1e-8)).sum(axis=1))

                # value loss
                V = O @ self.Vw + self.Vb
                ret = np.array([ret_buf[k] for k in j])
                loss_v = np.mean((V - ret) ** 2)

                # combined loss
                loss = loss_pi - self.entropy_coef * entropy + self.vf_coef * loss_v

                # naive SGD
                # gradients (approximate via finite diff not ideal; here simple pseudo gradient step)
                # For demo we use simple gradient descent on W via policy gradient surrogate
                # NOTE: This is intentionally simple to keep the example lightweight.
                grad_logits = P
                grad_logits[np.arange(len(j)), A] -= 1.0
                grad_logits *= (np.expand_dims(ADV * np.clip(ratio, 1.0 - self.clip, 1.0 + self.clip), 1) / len(j))

                dW = grad_logits.T @ O
                db = grad_logits.sum(axis=0)

                # value grads
                dVw = (2.0/len(j)) * O.T @ (V - ret)
                dVb = (2.0/len(j)) * np.sum(V - ret)

                self.W -= self.lr * dW
                self.b -= self.lr * db
                self.Vw -= self.lr * dVw
                self.Vb -= self.lr * dVb
