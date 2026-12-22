package medfsl.algo;

/** 一个 N-way K-shot Q-query 的 episode。 */
public final class Episode {
    public final int nWay, kShot, nQuery;
    public final int[] supportIdx, queryIdx;   // 数据集下标
    public final int[] supportLabel, queryLabel; // 0..nWay-1

    public Episode(int nWay, int kShot, int nQuery, int[] supportIdx, int[] queryIdx,
                   int[] supportLabel, int[] queryLabel) {
        this.nWay = nWay; this.kShot = kShot; this.nQuery = nQuery;
        this.supportIdx = supportIdx; this.queryIdx = queryIdx;
        this.supportLabel = supportLabel; this.queryLabel = queryLabel;
    }

    public int supportSize() { return supportIdx.length; }
    public int querySize() { return queryIdx.length; }
}
