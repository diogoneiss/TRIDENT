import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
s = s.replace('("mean", "hgb", "naive", "oracle_ab", "est_ab", "const",', '("mean", "hgb", "naive", "oracle_ab", "est_ab", "est_pat", "const",')
old = "        resid = y - oof\n"
new = '        fills["est_pat"][mis_te, j], a_pat = pattern_route(oof, p_mis_tr, p_mis_te, s0)\n        resid = y - oof\n'
assert old in s
s = s.replace(old, new)
assert '"b_hat": float(par_e[1]),' in s
s = s.replace('"b_hat": float(par_e[1]),', '"b_hat": float(par_e[1]), "a_pat": a_pat,')
old2 = "def run_config("
new2 = '''def pattern_route(oof, p_mis_tr, p_mis_te, s0):
    """Uses only how the mask tracks the prediction: probit of M on the prediction gives alpha = a/s, beta = b/s;
    no residual-shape term. fill = m0 + sigma*rho*phi(t)/(q(1-q)), rho = alpha*sigma, t = alpha*mu + beta."""
    alpha, beta = probit_fit(np.concatenate([oof, p_mis_tr]),
                             np.concatenate([np.zeros(len(oof), bool), np.ones(len(p_mis_tr), bool)]))
    rho = float(np.clip(alpha * s0, -0.95, 0.95))
    mu = p_mis_te.copy()
    for _ in range(5):
        t = alpha * mu + beta
        mu = p_mis_te + s0 * rho * np.exp(norm.logpdf(t) - norm.logcdf(-t))
    t = alpha * mu + beta
    fill = mu + s0 * rho * np.exp(norm.logpdf(t) - norm.logcdf(t))
    return fill, float(alpha / np.sqrt(max(1 - (alpha * s0) ** 2, 0.05)))


def run_config('''
assert old2 in s
s = s.replace(old2, new2, 1)
open(p, "w", encoding="utf-8").write(s)
print("patched")
