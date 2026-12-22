package medfsl.exp;

/** 推理侧的算法变体（同一骨干、不同校准策略）。 */
public final class Variant {
    public String name = "plain";
    public boolean calib = false;
    public double alpha = 0.4, beta = 0.3;
    public boolean perDim = false;
    public boolean pau = false;
    public int pauIters = 2;
    public float pauLambda = 0.4f;
    public float tau = 10f;

    public Variant(String name) { this.name = name; }

    public static Variant plain() { return new Variant("ProtoNet"); }

    public static Variant calib(double alpha, double beta) {
        Variant v = new Variant("ProtoNet+MVC");
        v.calib = true; v.alpha = alpha; v.beta = beta;
        return v;
    }

    public static Variant full(double alpha, double beta, int iters, float lambda) {
        Variant v = new Variant("ProtoNet+MVC+PAU");
        v.calib = true; v.alpha = alpha; v.beta = beta;
        v.pau = true; v.pauIters = iters; v.pauLambda = lambda;
        return v;
    }

    public String describe() {
        return String.format("%s(calib=%b,α=%.2f,β=%.2f,perDim=%b,pau=%b,it=%d)",
                name, calib, alpha, beta, perDim, pau, pauIters);
    }
}
