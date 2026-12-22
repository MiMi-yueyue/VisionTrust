package medfsl.algo;

/**
 * 原型网络核心：支撑集原型、余弦 logits、交叉熵，以及
 * 对特征张量解析求导（含原型依赖）。
 *
 * 约定：支撑集特征按「类优先」排列，第 k 类占 [k*K, (k+1)*K)。
 */
public final class ProtoNet {
    private ProtoNet() {}

    public static float[][] prototypes(float[][] sup, int nWay, int kShot) {
        int d = sup[0].length;
        float[][] p = new float[nWay][d];
        for (int k = 0; k < nWay; k++)
            for (int i = 0; i < kShot; i++) {
                float[] z = sup[k * kShot + i];
                for (int j = 0; j < d; j++) p[k][j] += z[j];
            }
        for (int k = 0; k < nWay; k++)
            for (int j = 0; j < d; j++) p[k][j] /= kShot;
        return p;
    }

    public static float norm(float[] v) {
        double s = 0;
        for (float x : v) s += (double) x * x;
        return (float) Math.sqrt(s) + 1e-8f;
    }

    public static float cosine(float[] a, float[] b) {
        double s = 0;
        for (int i = 0; i < a.length; i++) s += (double) a[i] * b[i];
        return (float) (s / ((double) norm(a) * norm(b)));
    }

    public static float[][] logits(float[][] q, float[][] p, float tau) {
        float[][] a = new float[q.length][p.length];
        for (int i = 0; i < q.length; i++)
            for (int k = 0; k < p.length; k++) a[i][k] = tau * cosine(q[i], p[k]);
        return a;
    }

    public static float[][] softmax(float[][] a) {
        float[][] s = new float[a.length][a[0].length];
        for (int i = 0; i < a.length; i++) {
            float mx = -Float.MAX_VALUE;
            for (float v : a[i]) mx = Math.max(mx, v);
            float sum = 0;
            for (int k = 0; k < a[i].length; k++) { s[i][k] = (float) Math.exp(a[i][k] - mx); sum += s[i][k]; }
            for (int k = 0; k < a[i].length; k++) s[i][k] /= sum;
        }
        return s;
    }

    public static float crossEntropy(float[][] a, int[] label) {
        int n = a.length;
        double loss = 0;
        for (int i = 0; i < n; i++) {
            float mx = -Float.MAX_VALUE;
            for (float v : a[i]) mx = Math.max(mx, v);
            double se = 0;
            for (float v : a[i]) se += Math.exp(v - mx);
            loss -= (a[i][label[i]] - mx - Math.log(se));
        }
        return (float) (loss / n);
    }

    public static int[] predict(float[][] a) {
        int[] out = new int[a.length];
        for (int i = 0; i < a.length; i++) {
            int best = 0;
            for (int k = 1; k < a[i].length; k++) if (a[i][k] > a[i][best]) best = k;
            out[i] = best;
        }
        return out;
    }

    public static float accuracy(int[] pred, int[] label) {
        int c = 0;
        for (int i = 0; i < pred.length; i++) if (pred[i] == label[i]) c++;
        return (float) c / pred.length;
    }

    /**
     * 解析梯度：dL/d(sup 特征) 与 dL/d(query 特征)。
     * 梯度同时经过「查询特征 → logits」与「支撑特征 → 原型 → logits」两条路径。
     */
    public static float[][] gradSupport(float[][] sup, float[][] qry, int[] qryLabel, int nWay, int kShot, float tau) {
        int d = sup[0].length;
        float[][] p = prototypes(sup, nWay, kShot);
        float[][] a = logits(qry, p, tau);
        float[][] s = softmax(a);
        int nq = qry.length;
        float[] mK = new float[nWay];
        for (int k = 0; k < nWay; k++) mK[k] = norm(p[k]);

        float[][] g = new float[nWay * kShot][d];
        for (int q = 0; q < nq; q++) {
            float nqNorm = norm(qry[q]);
            for (int k = 0; k < nWay; k++) {
                float gqk = (s[q][k] - (qryLabel[q] == k ? 1f : 0f)) / nq;
                if (gqk == 0f) continue;
                float cos = (float) (dot(qry[q], p[k]) / ((double) nqNorm * mK[k]));
                for (int j = 0; j < d; j++) {
                    float dcos = qry[q][j] / (nqNorm * mK[k]) - cos * p[k][j] / (mK[k] * mK[k]);
                    // 原型对支撑特征的依赖
                    for (int i = 0; i < kShot; i++) g[k * kShot + i][j] += tau * gqk * dcos / kShot;
                }
            }
        }
        return g;
    }

    public static float[][] gradQuery(float[][] sup, float[][] qry, int[] qryLabel, int nWay, int kShot, float tau) {
        int d = sup[0].length;
        float[][] p = prototypes(sup, nWay, kShot);
        float[][] a = logits(qry, p, tau);
        float[][] s = softmax(a);
        int nq = qry.length;
        float[] mK = new float[nWay];
        for (int k = 0; k < nWay; k++) mK[k] = norm(p[k]);
        float[][] g = new float[nq][d];
        for (int q = 0; q < nq; q++) {
            float nqNorm = norm(qry[q]);
            for (int k = 0; k < nWay; k++) {
                float gqk = (s[q][k] - (qryLabel[q] == k ? 1f : 0f)) / nq;
                if (gqk == 0f) continue;
                float cos = (float) (dot(qry[q], p[k]) / ((double) nqNorm * mK[k]));
                for (int j = 0; j < d; j++) {
                    g[q][j] += tau * gqk * (p[k][j] / (nqNorm * mK[k]) - cos * qry[q][j] / (nqNorm * nqNorm));
                }
            }
        }
        return g;
    }

    private static double dot(float[] a, float[] b) {
        double s = 0;
        for (int i = 0; i < a.length; i++) s += (double) a[i] * b[i];
        return s;
    }
}
