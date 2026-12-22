package medfsl.exp;

import medfsl.data.Dataset;

import java.nio.file.Path;

/** 数据与协议配置：类别划分、归一化统计、三种评测协议。 */
public final class Setup {

    public static final String[] BLOOD_CLASSES = {
            "嗜碱性粒细胞", "嗜酸性粒细胞", "有核红细胞", "未成熟粒细胞",
            "淋巴细胞", "单核细胞", "中性粒细胞", "血小板"
    };

    public Dataset train, val, test;
    public float[] mean, std;
    public int[] basePool, novelPool;
    public String source = "BloodMNIST (npz)";

    /**
     * 统一入口：npz（BloodMNIST）或目录式数据集。
     * 目录式要求 root/train, root/val, root/test 三个子目录，每个下面按类别分子目录；
     * 图像会被缩放到 -Dfsl.size（默认 84）的正方形。类别按名称排序后，
     * 后 20%（至少 3 类）作为新类，其余作为基类。
     */
    public static Setup load(Path p) throws Exception {
        if (java.nio.file.Files.isDirectory(p)) return loadFolder(p);
        Setup s = new Setup();
        s.train = Dataset.loadNpz(p, "train", BLOOD_CLASSES);
        s.val = Dataset.loadNpz(p, "val", BLOOD_CLASSES);
        s.test = Dataset.loadNpz(p, "test", BLOOD_CLASSES);
        float[][] st = s.train.channelStats();
        s.mean = st[0];
        s.std = new float[st[1].length];
        for (int i = 0; i < s.std.length; i++) s.std[i] = (float) Math.sqrt(st[1][i]);
        s.basePool = new int[]{0, 1, 2, 3, 4};
        s.novelPool = new int[]{5, 6, 7};
        return s;
    }

    static Setup loadFolder(Path root) throws Exception {
        int size = Integer.getInteger("fsl.size", 84);
        Path tr = root.resolve("train");
        Path va = root.resolve("val");
        Path te = root.resolve("test");
        java.util.TreeSet<String> names = new java.util.TreeSet<>();
        for (Path d : new Path[]{tr, va, te}) {
            if (!java.nio.file.Files.isDirectory(d)) continue;
            try (var s = java.nio.file.Files.list(d)) {
                s.filter(java.nio.file.Files::isDirectory).forEach(x -> names.add(x.getFileName().toString()));
            }
        }
        if (names.size() < 5) throw new IllegalStateException("目录式数据集至少需要 5 个类别: " + names);
        java.util.List<String> cls = new java.util.ArrayList<>(names);

        Setup s = new Setup();
        s.source = "目录式数据集 " + root;
        s.train = medfsl.data.FolderDataset.loadOrdered(tr, cls, size);
        s.val = java.nio.file.Files.isDirectory(va) ? medfsl.data.FolderDataset.loadOrdered(va, cls, size) : null;
        s.test = java.nio.file.Files.isDirectory(te) ? medfsl.data.FolderDataset.loadOrdered(te, cls, size) : s.train;
        if (s.val == null) s.val = subsample(s.train, Math.min(800, s.train.n), 7L);

        float[][] st = s.train.channelStats();
        s.mean = st[0];
        s.std = new float[st[1].length];
        for (int i = 0; i < s.std.length; i++) s.std[i] = (float) Math.sqrt(st[1][i]);

        int c = cls.size();
        int nNovel = Math.max(3, c / 5);
        int nBase = Math.max(2, c - nNovel);
        s.basePool = new int[nBase];
        for (int i = 0; i < nBase; i++) s.basePool[i] = i;
        s.novelPool = new int[Math.min(3, nNovel)];
        for (int i = 0; i < s.novelPool.length; i++) s.novelPool[i] = nBase + i;
        return s;
    }

    static Dataset subsample(Dataset d, int n, long seed) {
        java.util.Random r = new java.util.Random(seed);
        int m = Math.min(n, d.n);
        int[] idx = new int[m];
        for (int i = 0; i < m; i++) idx[i] = r.nextInt(d.n);
        return d.subset(idx);
    }

    public Dataset trainBase() { return train.filterClasses(basePool); }
    public Dataset valBase() { return val.filterClasses(basePool); }
    public Dataset testNovel() { return test.filterClasses(novelPool); }
    public Dataset testBase() { return test.filterClasses(basePool); }

    public String summary() {
        return String.format("train=%d val=%d test=%d | 基类=%d 新类=%d | 图像 %dx%dx%d",
                train.n, val.n, test.n, basePool.length, novelPool.length, train.c, train.h, train.w);
    }
}
