package medfsl.exp;

import medfsl.algo.ProtoNet;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/** 预先算好的特征库：评测时直接在特征空间做 episode，避免重复前向。 */
public final class Bank {
    public final float[][] feat;
    public final int[] label;
    public final int classes;
    public final List<int[]> perClass;

    public Bank(float[][] feat, int[] label, int classes) {
        this.feat = feat;
        this.label = label;
        this.classes = classes;
        List<List<Integer>> tmp = new ArrayList<>();
        for (int i = 0; i < classes; i++) tmp.add(new ArrayList<>());
        for (int i = 0; i < label.length; i++) tmp.get(label[i]).add(i);
        this.perClass = new ArrayList<>();
        for (List<Integer> l : tmp) {
            int[] a = new int[l.size()];
            for (int i = 0; i < a.length; i++) a[i] = l.get(i);
            perClass.add(a);
        }
    }

    public static final class Ep {
        public int[] supIdx, qryIdx, supLab, qryLab;
        public int nWay;
    }

    /** 从特征库采样一个 episode。 */
    public static Ep sample(Bank bank, int[] classPool, int nWay, int kShot, int nQuery, Random rnd) {
        int[] pool = classPool.clone();
        for (int i = 0; i < nWay; i++) {
            int j = i + rnd.nextInt(pool.length - i);
            int t = pool[i]; pool[i] = pool[j]; pool[j] = t;
        }
        Ep e = new Ep();
        e.nWay = nWay;
        e.supIdx = new int[nWay * kShot];
        e.qryIdx = new int[nWay * nQuery];
        e.supLab = new int[nWay * kShot];
        e.qryLab = new int[nWay * nQuery];
        int si = 0, qi = 0;
        for (int c = 0; c < nWay; c++) {
            int[] idx = bank.perClass.get(pool[c]);
            int need = kShot + nQuery;
            int[] pick = new int[idx.length];
            System.arraycopy(idx, 0, pick, 0, idx.length);
            for (int i = 0; i < need; i++) {
                int j = i + rnd.nextInt(pick.length - i);
                int t = pick[i]; pick[i] = pick[j]; pick[j] = t;
            }
            for (int i = 0; i < kShot; i++) { e.supIdx[si] = pick[i]; e.supLab[si] = c; si++; }
            for (int i = 0; i < nQuery; i++) { e.qryIdx[qi] = pick[kShot + i]; e.qryLab[qi] = c; qi++; }
        }
        return e;
    }

    public float[][] take(int[] idx) {
        float[][] out = new float[idx.length][];
        for (int i = 0; i < idx.length; i++) out[i] = feat[idx[i]];
        return out;
    }

    public static float accuracy(int[] pred, int[] lab) {
        return ProtoNet.accuracy(pred, lab);
    }
}
