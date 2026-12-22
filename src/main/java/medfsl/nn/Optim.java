package medfsl.nn;

import java.util.List;

/** Adam / SGD 优化器（作用在 Param 列表上）。 */
public final class Optim {
    public enum Kind { ADAM, SGD }

    private final Kind kind;
    private double lr;
    private final double beta1, beta2, eps, wd, momentum;
    private final java.util.IdentityHashMap<Param, float[]> m = new java.util.IdentityHashMap<>();
    private final java.util.IdentityHashMap<Param, float[]> v = new java.util.IdentityHashMap<>();
    private int step = 0;

    public Optim(Kind kind, double lr) {
        this(kind, lr, 0.9, 0.999, 1e-8, 0.0, 0.9);
    }

    public Optim(Kind kind, double lr, double beta1, double beta2, double eps, double wd, double momentum) {
        this.kind = kind; this.lr = lr;
        this.beta1 = beta1; this.beta2 = beta2; this.eps = eps; this.wd = wd; this.momentum = momentum;
    }

    public double lr() { return lr; }
    public void setLr(double v) { lr = v; }

    public void step(List<Param> ps) {
        step++;
        for (Param p : ps) {
            float[] mm = m.computeIfAbsent(p, k -> new float[k.size()]);
            float[] vv = v.computeIfAbsent(p, k -> new float[k.size()]);
            for (int i = 0; i < p.v.length; i++) {
                double g = p.g[i];
                if (wd > 0) g += wd * p.v[i];
                if (kind == Kind.ADAM) {
                    mm[i] = (float) (beta1 * mm[i] + (1 - beta1) * g);
                    vv[i] = (float) (beta2 * vv[i] + (1 - beta2) * g * g);
                    double mh = mm[i] / (1 - Math.pow(beta1, step));
                    double vh = vv[i] / (1 - Math.pow(beta2, step));
                    p.v[i] -= (float) (lr * mh / (Math.sqrt(vh) + eps));
                } else {
                    mm[i] = (float) (momentum * mm[i] + g);
                    p.v[i] -= (float) (lr * mm[i]);
                }
            }
        }
    }
}
