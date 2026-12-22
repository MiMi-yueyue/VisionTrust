package medfsl.algo;

import medfsl.data.Dataset;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/** 情景式采样：从给定类别池中抽 N 类，每类 K 个支撑样本 + Q 个查询样本。 */
public final class EpisodeSampler {
    private final List<int[]> perClass;
    private final int[] classPool;
    private final Random rnd;

    public EpisodeSampler(Dataset ds, int[] classPool, long seed) {
        this.perClass = ds.indexByClass();
        this.classPool = classPool.clone();
        this.rnd = new Random(seed);
    }

    public Episode sample(int nWay, int kShot, int nQuery) {
        if (nWay > classPool.length) throw new IllegalArgumentException("nWay > #classes");
        int[] pool = classPool.clone();
        // 部分洗牌
        for (int i = 0; i < nWay; i++) {
            int j = i + rnd.nextInt(pool.length - i);
            int t = pool[i]; pool[i] = pool[j]; pool[j] = t;
        }
        List<Integer> sup = new ArrayList<>(), qry = new ArrayList<>();
        List<Integer> supL = new ArrayList<>(), qryL = new ArrayList<>();
        for (int c = 0; c < nWay; c++) {
            int[] idx = perClass.get(pool[c]);
            int need = kShot + nQuery;
            if (idx.length < need)
                throw new IllegalStateException("class " + pool[c] + " has only " + idx.length + " samples, need " + need);
            int[] pick = new int[need];
            System.arraycopy(idx, 0, pick, 0, need);
            for (int i = 0; i < need; i++) {
                int j = i + rnd.nextInt(need - i);
                int t = pick[i]; pick[i] = pick[j]; pick[j] = t;
            }
            for (int i = 0; i < kShot; i++) { sup.add(pick[i]); supL.add(c); }
            for (int i = kShot; i < need; i++) { qry.add(pick[i]); qryL.add(c); }
        }
        return new Episode(nWay, kShot, nQuery, toArr(sup), toArr(qry), toArr(supL), toArr(qryL));
    }

    private static int[] toArr(List<Integer> l) {
        int[] a = new int[l.size()];
        for (int i = 0; i < a.length; i++) a[i] = l.get(i);
        return a;
    }
}
