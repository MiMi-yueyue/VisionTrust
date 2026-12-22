package medfsl.algo;

/** 原型自适应更新（PAU）：用查询样本的软分配迭代修正原型（直推式）。 */
public final class ProtoRefiner {
    private ProtoRefiner() {}

    public static float[][] refine(float[][] sup, int nWay, int kShot, float[][] qry,
                                   float tau, int iters, float lambda) {
        float[][] p = ProtoNet.prototypes(sup, nWay, kShot);
        int d = sup[0].length;
        for (int it = 0; it < iters; it++) {
            float[][] a = ProtoNet.logits(qry, p, tau);
            float[][] w = ProtoNet.softmax(a);
            float[][] num = new float[nWay][d];
            float[] den = new float[nWay];
            for (int k = 0; k < nWay; k++)
                for (int i = 0; i < kShot; i++) {
                    float[] z = sup[k * kShot + i];
                    for (int j = 0; j < d; j++) num[k][j] += z[j];
                    den[k] += 1f;
                }
            for (int q = 0; q < qry.length; q++)
                for (int k = 0; k < nWay; k++) {
                    float wk = lambda * w[q][k];
                    if (wk < 1e-4f) continue;
                    for (int j = 0; j < d; j++) num[k][j] += wk * qry[q][j];
                    den[k] += wk;
                }
            for (int k = 0; k < nWay; k++)
                for (int j = 0; j < d; j++) p[k][j] = num[k][j] / Math.max(den[k], 1e-6f);
        }
        return p;
    }
}
