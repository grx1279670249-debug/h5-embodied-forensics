"""Masked, permutation-equivariant PPO on the public WP1b belief summary (NumPy)."""
from pathlib import Path

import numpy as np


FEATURE_SCHEMA = "wp1b.belief-policy.7x10.v1"
PARAMETERS = ("actor_local", "actor_global", "actor_bias", "actor_readout",
              "critic_input", "critic_bias", "critic_readout", "critic_offset")


def initial_parameters(seed, width=32):
    rng = np.random.default_rng(seed)
    def weights(shape, scale):
        return (scale*rng.standard_normal(shape)).astype("float32")
    return {
        "actor_local": weights((7,width), 1/np.sqrt(17)),
        "actor_global": weights((10,width), 1/np.sqrt(17)),
        "actor_bias": np.zeros(width, dtype="float32"),
        "actor_readout": weights(width, .1/np.sqrt(width)),
        "critic_input": weights((17,width), 1/np.sqrt(17)),
        "critic_bias": np.zeros(width, dtype="float32"),
        "critic_readout": weights(width, 1/np.sqrt(width)),
        "critic_offset": np.array([-5.], dtype="float32")}


def feature_batch(local, shared, valid):
    """Prepare a batch; features input by the environment retain their native units."""
    x = np.asarray(local, dtype="float32").copy()
    g = np.asarray(shared, dtype="float32").copy()
    mask = np.asarray(valid, dtype=bool)
    if x.ndim==2:
        x, g, mask = x[None], g[None], mask[None]
    if (x.ndim!=3 or x.shape[-1]!=7 or g.shape!=(len(x),10) or mask.shape!=x.shape[:2]
            or np.any(~mask.any(axis=1)) or not np.isfinite(g).all() or not np.isfinite(x).all()):
        raise ValueError("invalid WP1b belief fields or empty legal action set")
    x[:,:,4] /= 7.
    g[:,8] /= 12.
    g[:,9] /= 100.
    return x,g,mask


def forward(p, data):
    x,g,mask = data
    a = np.tanh(x @ p["actor_local"] + (g @ p["actor_global"] + p["actor_bias"])[:,None,:])
    logits = np.where(mask, a @ p["actor_readout"], -np.inf)
    exp = np.exp(logits - logits.max(axis=1,keepdims=True))
    prob = exp / exp.sum(axis=1,keepdims=True)
    pooled = np.concatenate([x.mean(axis=1),g],axis=1)
    c = np.tanh(pooled @ p["critic_input"] + p["critic_bias"])
    value = c @ p["critic_readout"] + p["critic_offset"]
    return prob, value, (a,pooled,c)


def act(p, features, rng=None):
    prob, value, _ = forward(p, feature_batch(*features))
    # Public episode rows are sorted by patch ID. argmax selects the first exact tie.
    which = int(np.argmax(prob[0])) if rng is None else int(rng.choice(len(prob[0]),p=prob[0]))
    return which, float(np.log(prob[0,which])), float(value[0])


def load_policy(path):
    """Load only policy tensors, with no training environment or private information."""
    with np.load(Path(path),allow_pickle=False) as src:
        if str(src["schema"]) != FEATURE_SCHEMA:
            raise ValueError("unsupported checkpoint feature schema")
        params = {k:src[k] for k in PARAMETERS}
    def policy(local, shared, valid):
        return act(params,(local,shared,valid))[0]
    def scores(local, shared, valid):
        prob, _, _ = forward(params,feature_batch(local,shared,valid))
        return prob[0].copy()
    policy.scores = scores
    return policy


def objective(p,data,action,old_logp,adv,target,cfg):
    prob,value,(hidden,pooled,critic) = forward(p,data)
    n = len(action)
    idx = np.arange(n)
    lp = np.log(np.maximum(prob[idx,action], 1e-30))
    ratio = np.exp(np.clip(lp-old_logp,-40,40))
    clip = cfg["clip_ratio"]
    surrogate = np.minimum(ratio*adv, np.clip(ratio,1-clip,1+clip)*adv)
    active = ((adv>=0)&(ratio<=1+clip)) | ((adv<0)&(ratio>=1-clip))
    d_logp = -ratio*adv*active/n
    grad_logits = -prob*d_logp[:,None]
    grad_logits[idx,action] += d_logp
    logprobs = np.log(np.maximum(prob,1e-30))
    neg_entropy = (prob*logprobs).sum(axis=1,keepdims=True)
    grad_logits += cfg["entropy_coef"]/n*prob*(logprobs-neg_entropy)
    v_error = value-target
    grad_value = cfg["value_coef"]*v_error/n
    flat_x = data[0].reshape(-1,7)
    grad_hidden = grad_logits[:,:,None]*p["actor_readout"]*(1-hidden**2)
    grad_critic = grad_value[:,None]*p["critic_readout"]*(1-critic**2)
    gradients = {
        "actor_local": flat_x.T @ grad_hidden.reshape(-1,hidden.shape[-1]),
        "actor_global": data[1].T @ grad_hidden.sum(axis=1),
        "actor_bias": grad_hidden.sum(axis=(0,1)),
        "actor_readout": hidden.reshape(-1,hidden.shape[-1]).T @ grad_logits.ravel(),
        "critic_input": pooled.T @ grad_critic, "critic_bias": grad_critic.sum(axis=0),
        "critic_readout": critic.T @ grad_value,
        "critic_offset": np.array([grad_value.sum()],dtype="float32")}
    loss = -surrogate.mean() + .5*cfg["value_coef"]*np.square(v_error).mean() + cfg["entropy_coef"]*neg_entropy.mean()
    return float(loss), gradients


class Optimizer:
    def __init__(self, params):
        self.m = {k:np.zeros_like(t) for k,t in params.items()}
        self.v = {k:np.zeros_like(t) for k,t in params.items()}
        self.t = 0

    def step(self, params, gradients, cfg):
        norm = np.sqrt(sum(float(np.vdot(t,t)) for t in gradients.values()))
        if not np.isfinite(norm):
            raise ArithmeticError("non-finite PPO gradient")
        scale = min(1.,cfg["max_grad_norm"]/max(norm,1e-12))
        self.t += 1
        for key, raw in gradients.items():
            grad = raw*scale
            m,v = self.m[key],self.v[key]
            m *= .9
            m += .1*grad
            v *= .999
            v += .001*grad*grad
            params[key] -= cfg["learning_rate"]*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)


def advantages(reward, value, terminal, next_value, lam):
    a = np.zeros(len(reward), dtype="float32")
    carry = 0.
    for i in reversed(range(len(reward))):
        cont = 1-int(terminal[i])
        delta = reward[i] + cont*next_value - value[i]
        carry = delta + cont*lam*carry
        a[i] = carry
        next_value = value[i]
    return a, a+value


def update(params, optimizer, trajectory, cfg, rng):
    x,g,mask = feature_batch(trajectory["local"],trajectory["shared"],trajectory["valid"])
    arrays = [np.asarray(trajectory[k]) for k in ("action","logp","adv","target")]
    arrays[2] = (arrays[2] - arrays[2].mean()) / (arrays[2].std()+1e-8)
    losses = []
    for _ in range(cfg["epochs"]):
        order = rng.permutation(len(x))
        for offset in range(0,len(x),cfg["minibatch"]):
            idx = order[offset:offset+cfg["minibatch"]]
            loss,grad = objective(params,(x[idx],g[idx],mask[idx]),*(r[idx] for r in arrays),cfg)
            optimizer.step(params,grad,cfg)
            losses.append(loss)
    return float(np.mean(losses))
