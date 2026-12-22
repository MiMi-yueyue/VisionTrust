package medfsl.web;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import medfsl.algo.Calibrator;
import medfsl.algo.ProtoNet;
import medfsl.algo.ProtoRefiner;
import medfsl.data.Dataset;
import medfsl.exp.ModelIO;
import medfsl.exp.Setup;
import medfsl.exp.Variant;
import medfsl.nn.ResNet12;
import medfsl.tensor.Tensor;
import medfsl.util.Json;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;

/**
 * 医疗影像小样本诊断工作台（纯 JDK HttpServer）。
 * 提供：真实测试图像画廊、支持集/查询集交互、原型分类 + 校准 + 原型更新、
 * 特征空间 PCA 可视化、端侧延迟统计。
 */
public final class WebServer {

    static Path root = Paths.get("").toAbsolutePath();
    static Path webDir = root.resolve("web");
    static Setup setup;
    static final Map<String, ResNet12> MODELS = new LinkedHashMap<>();
    static final Map<String, Calibrator> CALIBS = new ConcurrentHashMap<>();
    static final Map<String, float[]> FEAT_CACHE = new ConcurrentHashMap<>();
    static final Map<Integer, float[]> UPLOADS = new ConcurrentHashMap<>();
    static final List<Integer> galleryIds = new ArrayList<>();
    static int uploadSeq = -1;

    public static void start(int port) throws Exception {
        setup = Setup.load(root.resolve("data/bloodmnist.npz"));
        EvidenceBase.load(root.resolve("data/evidence.json"));
        loadModels();
        buildGallery();

        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", port), 0);
        srv.createContext("/api/state", WebServer::state);
        srv.createContext("/api/predict", WebServer::predict);
        srv.createContext("/api/upload", WebServer::upload);
        srv.createContext("/api/verify", WebServer::verify);
        srv.createContext("/api/evidence", WebServer::evidence);
        srv.createContext("/img", WebServer::img);
        srv.createContext("/", WebServer::staticFile);
        srv.setExecutor(Executors.newFixedThreadPool(4));
        srv.start();
        System.out.println("[web] VisionTrust 已启动: http://127.0.0.1:" + port + "/");
        System.out.println("[web] 已加载模型: " + MODELS.keySet() + "，测试图像 " + setup.test.n + " 张");
        System.out.println("[web] 本地证据库: " + EvidenceBase.size() + " 条");
    }

    static void loadModels() {
        String[][] defs = {{"ours", "本方案 ResNet12+校准"}, {"proto", "ProtoNet 基线"},
                {"maml", "FOMAML"}, {"ce", "普通 ResNet12"}};
        for (String[] d : defs) {
            Path p = root.resolve("models/" + d[0] + ".bin");
            if (Files.exists(p)) {
                try {
                    ResNet12 net = ModelIO.load(p);
                    net.setTrain(false);
                    MODELS.put(d[0], net);
                } catch (Exception e) {
                    System.out.println("[web] 载入 " + d[0] + " 失败: " + e.getMessage());
                }
            }
        }
        if (MODELS.isEmpty()) System.out.println("[web] 未找到 models/*.bin，请先运行 run 命令");
    }

    static void buildGallery() {
        // 每个类别随机取 8 张真实测试图像，避免固定取前 N 张带来的采样偏差
        java.util.Random r = new java.util.Random(2024);
        List<List<Integer>> byClass = new ArrayList<>();
        for (int i = 0; i < setup.test.classes; i++) byClass.add(new ArrayList<>());
        for (int i = 0; i < setup.test.n; i++) byClass.get(setup.test.y[i]).add(i);
        for (List<Integer> l : byClass) {
            java.util.Collections.shuffle(l, r);
            for (int k = 0; k < Math.min(8, l.size()); k++) galleryIds.add(l.get(k));
        }
    }

    // ---------------- handlers ----------------
    static void state(HttpExchange ex) throws IOException {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("dataset", "BloodMNIST · 外周血细胞显微图像 28×28");
        m.put("classes", Setup.BLOOD_CLASSES);
        m.put("base_classes", setup.basePool);
        m.put("novel_classes", setup.novelPool);
        List<Object> ms = new ArrayList<>();
        for (Map.Entry<String, ResNet12> e : MODELS.entrySet()) {
            Map<String, Object> mm = new LinkedHashMap<>();
            mm.put("id", e.getKey());
            mm.put("params", e.getValue().paramCount());
            mm.put("feature_dim", e.getValue().featureDim());
            ms.add(mm);
        }
        m.put("models", ms);
        List<Object> gallery = new ArrayList<>();
        for (int id : galleryIds) {
            Map<String, Object> g = new LinkedHashMap<>();
            g.put("id", id);
            g.put("label", setup.test.y[id]);
            g.put("labelName", Setup.BLOOD_CLASSES[setup.test.y[id]]);
            gallery.add(g);
        }
        m.put("gallery", gallery);
        m.put("results", readResultsMeta());
        m.put("engine", "VisionTrust 1.0 / Java 21");
        m.put("evidenceCount", EvidenceBase.size());
        send(ex, 200, "application/json", Json.write(m).getBytes(StandardCharsets.UTF_8));
    }

    static void evidence(HttpExchange ex) throws IOException {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("count", EvidenceBase.size());
        out.put("docs", EvidenceBase.all());
        out.put("note", "本地课程演示证据库；检索分数只表示词面相关性，不代表临床证据等级。");
        sendJson(ex, 200, out);
    }

    /**
     * 声明核验：比较用户声明与视觉模型输出、置信度及适用范围，
     * 并从本地方法证据库检索可追溯说明。规则透明可审计，不调用在线大模型。
     */
    @SuppressWarnings("unchecked")
    static void verify(HttpExchange ex) throws IOException {
        try {
            long t0 = System.nanoTime();
            Map<String, Object> req = (Map<String, Object>) Json.parse(
                    new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            String claim = String.valueOf(req.getOrDefault("claim", "")).trim();
            String predName = String.valueOf(req.getOrDefault("predName", "")).trim();
            double conf = num(req.getOrDefault("confidence", 0));
            List<Object> classNames = (List<Object>) req.getOrDefault("classNames", List.of());
            List<Object> probs = (List<Object>) req.getOrDefault("probs", List.of());
            if (claim.isBlank()) {
                sendJson(ex, 400, Map.of("error", "声明不能为空"));
                return;
            }
            if (claim.length() > 500) claim = claim.substring(0, 500);

            List<Map<String, Object>> checks = new ArrayList<>();
            List<String> blockReasons = new ArrayList<>();
            boolean hasWarn = false;

            // 1) 范围与绝对化表述检查
            String overclaim = "";
            java.util.regex.Matcher om = java.util.regex.Pattern
                    .compile("确诊|白血病|急性|用药|处方|治愈|百分之百|100\\s*%|肯定|绝对|必然|一定")
                    .matcher(claim);
            if (om.find()) overclaim = om.group();
            if (!overclaim.isEmpty()) {
                blockReasons.add("越界/绝对化表述“" + overclaim + "”");
                checks.add(check("scope", "block", "适用范围越界",
                        "系统只做 8 类血细胞的小样本研究性分类，不能确诊白血病、给出用药结论或承诺 100% 正确。"));
            } else {
                checks.add(check("scope", "pass", "表述范围合规",
                        "未出现确诊、绝对化或超出血细胞分类范围的断言。"));
            }

            // 2) 声明中是否出现明确的类别，以及与 top-1 的一致性
            List<String> asserted = new ArrayList<>();
            for (String c : Setup.BLOOD_CLASSES) if (claim.contains(c)) asserted.add(c);
            if (asserted.isEmpty()) {
                hasWarn = true;
                checks.add(check("label", "warn", "未发现明确类别",
                        "声明未直接断言 8 类中的某一类，只能核验其表述强度，无法做类别一致性检查。"));
            } else if (asserted.contains(predName) && asserted.size() == 1) {
                checks.add(check("label", "pass", "类别一致",
                        "声明中的类别“" + asserted.get(0) + "”与当前 top-1 预测一致。"));
            } else if (!asserted.contains(predName)) {
                blockReasons.add("声明类别与视觉预测冲突");
                checks.add(check("label", "block", "类别冲突",
                        "声明写的是“" + String.join("、", asserted) + "”，但当前 top-1 是“" + predName + "”。"));
            } else {
                hasWarn = true;
                checks.add(check("label", "warn", "声明含多个类别",
                        "请把核验限定为一个明确的 top-1 类别，避免把其它类别误写成结论。"));
            }

            // 3) 置信度与 top1-top2 间隔
            if (conf >= 0.80) {
                checks.add(check("confidence", "pass", "置信度充足",
                        String.format(Locale.ROOT, "当前 top-1 置信度 %.1f%%，高于演示阈值 80%%；仍不等于临床概率。", conf * 100)));
            } else if (conf >= 0.60) {
                hasWarn = true;
                checks.add(check("confidence", "warn", "置信度中等",
                        String.format(Locale.ROOT, "当前 top-1 置信度 %.1f%%，建议补充支持样本或人工复核。", conf * 100)));
            } else {
                hasWarn = true;
                checks.add(check("confidence", "warn", "证据不足，应拒答",
                        String.format(Locale.ROOT, "当前 top-1 置信度仅 %.1f%%，不应给出确定性分类结论。", conf * 100)));
            }
            double margin = 0;
            if (!probs.isEmpty()) {
                List<Double> ps = new ArrayList<>();
                for (Object p : probs) ps.add(num(p));
                ps.sort(java.util.Collections.reverseOrder());
                margin = ps.get(0) - (ps.size() > 1 ? ps.get(1) : 0);
                if (margin >= 0.15) {
                    checks.add(check("margin", "pass", "类别间隔清晰",
                            String.format(Locale.ROOT, "top-1 比 top-2 高 %.1f 个百分点。", margin * 100)));
                } else {
                    hasWarn = true;
                    checks.add(check("margin", "warn", "类别边界模糊",
                            String.format(Locale.ROOT, "top-1 仅比 top-2 高 %.1f 个百分点，建议复核。", margin * 100)));
                }
            }

            // 4) 本地证据检索：为方法层面提供出处，不作为临床事实依据
            String q = claim + " " + predName + " 置信度 小样本 视觉 分类 证据";
            List<Map<String, Object>> hits = EvidenceBase.search(q, 3);
            if (hits.isEmpty()) {
                hasWarn = true;
                checks.add(check("retrieval", "warn", "无检索命中",
                        "本地证据库未找到相关条目；该声明缺少可追溯的方法说明。"));
            } else {
                checks.add(check("retrieval", "pass", "已检索到方法证据",
                        "本地 BM25 返回 " + hits.size() + " 条可追溯条目；词面分数不代表证据真实性或医学效力。"));
            }

            String verdict = blockReasons.isEmpty() ? (hasWarn ? "caution" : "supported") : "blocked";
            String verdictName = switch (verdict) {
                case "supported" -> "证据支持";
                case "caution" -> "需谨慎";
                default -> "已拦截";
            };
            String headline;
            if (verdict.equals("supported")) {
                headline = "声明与当前可核验输出一致";
            } else if (verdict.equals("blocked")) {
                headline = "声明被拦截：" + String.join("；", blockReasons);
            } else {
                headline = "证据不足，暂不能支持确定性结论";
            }
            String report;
            int nCls = classNames.size() > 0 ? classNames.size() : 3;
            if (verdict.equals("supported")) {
                report = String.format(Locale.ROOT,
                        "在给定的 %d 类支持集下，模型将查询图像判为「%s」，原型相似度置信度为 %.1f%%%s。该结论只表示支持集内的相对相似度，不构成医学诊断。",
                        nCls, predName, conf * 100, probs.size() > 1 ? String.format(Locale.ROOT, "，领先第二名 %.1f 个百分点", margin * 100) : "");
            } else if (verdict.equals("blocked")) {
                report = "该声明已被拦截（" + String.join("；", blockReasons) + "）。当前模型能够核验的输出只有：在给定支持集下预测「"
                        + predName + "」，置信度 " + String.format(Locale.ROOT, "%.1f%%", conf * 100) + "；请勿扩写为诊断或治疗结论。";
            } else {
                report = "现有证据不足以支持确定性结论。模型预测为「" + predName + "」，置信度 "
                        + String.format(Locale.ROOT, "%.1f%%", conf * 100) + "；建议补充支持样本、检查输入分布或人工复核。";
            }
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("verdict", verdict);
            out.put("verdictName", verdictName);
            out.put("headline", headline);
            out.put("checks", checks);
            out.put("evidence", hits);
            out.put("report", report);
            out.put("latencyMs", round((System.nanoTime() - t0) / 1e6));
            out.put("grounding", "规则核验 + 本地词面检索；未调用在线大模型");
            sendJson(ex, 200, out);
        } catch (Exception e) {
            sendJson(ex, 500, Map.of("error", String.valueOf(e)));
        }
    }

    static Map<String, Object> check(String code, String level, String title, String detail) {
        Map<String, Object> c = new LinkedHashMap<>();
        c.put("code", code); c.put("level", level); c.put("title", title); c.put("detail", detail);
        return c;
    }

    static Object readResultsMeta() {
        try {
            Path p = root.resolve("results/results.json");
            if (!Files.exists(p)) return null;
            Object o = Json.parse(Files.readString(p, StandardCharsets.UTF_8));
            if (o instanceof Map<?, ?> mm) {
                Map<String, Object> out = new LinkedHashMap<>();
                out.put("meta", mm.get("meta"));
                out.put("main", mm.get("main"));
                return out;
            }
        } catch (Exception ignored) { }
        return null;
    }

    @SuppressWarnings("unchecked")
    static void predict(HttpExchange ex) throws IOException {
        try {
            String body = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            Map<String, Object> req = (Map<String, Object>) Json.parse(body);
            String modelId = (String) req.getOrDefault("model", "ours");
            ResNet12 net = MODELS.get(modelId);
            if (net == null) { sendJson(ex, 400, Map.of("error", "模型未加载: " + modelId)); return; }

            List<Object> supportRaw = (List<Object>) req.get("support");
            List<Object> queryRaw = (List<Object>) req.get("query");
            Map<String, Object> calib = (Map<String, Object>) req.getOrDefault("calib", Map.of());
            Map<String, Object> pau = (Map<String, Object>) req.getOrDefault("pau", Map.of());
            boolean useCalib = Boolean.TRUE.equals(calib.getOrDefault("on", false));
            double alpha = num(calib.getOrDefault("alpha", 0.4));
            double beta = num(calib.getOrDefault("beta", 0.3));
            boolean usePau = Boolean.TRUE.equals(pau.getOrDefault("on", false));
            int iters = (int) num(pau.getOrDefault("iters", 2));
            float lambda = (float) num(pau.getOrDefault("lambda", 0.4));

            // 支撑集按类别分组
            int nWay = supportRaw.size();
            if (nWay < 2) { sendJson(ex, 400, Map.of("error", "支持集至少需要 2 个类别")); return; }
            if (queryRaw == null || queryRaw.isEmpty()) { sendJson(ex, 400, Map.of("error", "请至少选择 1 张待诊断图像")); return; }
            List<float[]> supFeat = new ArrayList<>();
            int kShot = -1;
            for (Object o : supportRaw) {
                List<Object> ids = (List<Object>) o;
                if (ids.size() < 2) { sendJson(ex, 400, Map.of("error", "每个类别至少 2 个支撑样本")); return; }
                if (kShot < 0) kShot = ids.size();
                if (ids.size() != kShot) { sendJson(ex, 400, Map.of("error", "各类别的支撑样本数需保持一致")); return; }
                for (Object id : ids) supFeat.add(feature(net, modelId, ((Number) id).intValue()));
            }
            log(galleryIds.size() + " gallery / " + supFeat.size() + " support");
            float[][] sup = supFeat.toArray(new float[0][]);
            List<float[]> qFeat = new ArrayList<>();
            for (Object id : queryRaw) qFeat.add(feature(net, modelId, ((Number) id).intValue()));
            float[][] qry = qFeat.toArray(new float[0][]);

            Calibrator cal = useCalib ? calibrator(modelId, net) : null;
            double drift = 1.0;
            if (useCalib) {
                float[] tm = cal.taskMean(sup);
                float ts = cal.taskScale(sup);
                drift = ts / cal.scaleBase;
                for (int i = 0; i < sup.length; i++) sup[i] = cal.apply(sup[i], tm, ts, alpha, beta);
                for (int i = 0; i < qry.length; i++) qry[i] = cal.apply(qry[i], tm, ts, alpha, beta);
            }

            long t0 = System.nanoTime();
            float[][] proto = usePau
                    ? ProtoRefiner.refine(sup, nWay, kShot, qry, 10f, iters, lambda)
                    : ProtoNet.prototypes(sup, nWay, kShot);
            float[][] logits = ProtoNet.logits(qry, proto, 10f);
            float[][] probs = ProtoNet.softmax(logits);
            double inferMs = (System.nanoTime() - t0) / 1e6;

            List<Object> qOut = new ArrayList<>();
            for (int i = 0; i < qry.length; i++) {
                Map<String, Object> q = new LinkedHashMap<>();
                int best = 0;
                for (int k = 1; k < nWay; k++) if (probs[i][k] > probs[i][best]) best = k;
                q.put("pred", best);
                q.put("confidence", round(probs[i][best]));
                List<Object> pr = new ArrayList<>();
                for (float p : probs[i]) pr.add(round(p));
                q.put("probs", pr);
                qOut.add(q);
            }

            Map<String, Object> out = new LinkedHashMap<>();
            out.put("queries", qOut);
            out.put("kShot", kShot);
            out.put("nWay", nWay);
            out.put("drift", round(drift));
            out.put("latencyMs", round(inferMs));
            out.put("pca", pca(sup, proto, qry));
            out.put("model", modelId);
            sendJson(ex, 200, out);
        } catch (Exception e) {
            sendJson(ex, 500, Map.of("error", String.valueOf(e)));
        }
    }

    static void log(String s) {
        if (Boolean.getBoolean("fsl.debug")) System.out.println("[web] " + s);
    }

    @SuppressWarnings("unchecked")
    static void upload(HttpExchange ex) throws IOException {
        try {
            String body = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            Map<String, Object> req = (Map<String, Object>) Json.parse(body);
            String data = (String) req.get("dataUrl");
            int comma = data.indexOf(',');
            byte[] png = java.util.Base64.getDecoder().decode(data.substring(comma + 1));
            BufferedImage src = ImageIO.read(new ByteArrayInputStream(png));
            if (src == null) throw new IllegalArgumentException("无法解析图像");
            BufferedImage small = new BufferedImage(28, 28, BufferedImage.TYPE_INT_RGB);
            java.awt.Graphics2D g = small.createGraphics();
            g.setRenderingHint(java.awt.RenderingHints.KEY_INTERPOLATION,
                    java.awt.RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.drawImage(src, 0, 0, 28, 28, null);
            g.dispose();
            float[] img = new float[3 * 28 * 28];
            for (int y = 0; y < 28; y++)
                for (int x = 0; x < 28; x++) {
                    int rgb = small.getRGB(x, y);
                    img[y * 28 + x] = ((rgb >> 16) & 0xFF) / 255f;
                    img[28 * 28 + y * 28 + x] = ((rgb >> 8) & 0xFF) / 255f;
                    img[2 * 28 * 28 + y * 28 + x] = (rgb & 0xFF) / 255f;
                }
            int id = uploadSeq--;
            UPLOADS.put(id, img);
            sendJson(ex, 200, Map.of("id", id));
        } catch (Exception e) {
            sendJson(ex, 500, Map.of("error", String.valueOf(e)));
        }
    }

    static void img(HttpExchange ex) throws IOException {
        String q = ex.getRequestURI().getQuery();
        int id = 0;
        for (String kv : q.split("&")) if (kv.startsWith("id=")) id = Integer.parseInt(kv.substring(3));
        float[] im = id < 0 ? UPLOADS.get(id) : imageOf(id);
        if (im == null) { send(ex, 404, "text/plain", "not found".getBytes()); return; }
        BufferedImage bi = new BufferedImage(28, 28, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < 28; y++)
            for (int x = 0; x < 28; x++) {
                int r = clamp(im[y * 28 + x]), g2 = clamp(im[784 + y * 28 + x]), b = clamp(im[1568 + y * 28 + x]);
                bi.setRGB(x, y, (r << 16) | (g2 << 8) | b);
            }
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        ImageIO.write(bi, "png", bos);
        send(ex, 200, "image/png", bos.toByteArray());
    }

    static int clamp(float v) { return Math.max(0, Math.min(255, Math.round(v * 255))); }

    static float[] imageOf(int id) {
        int stride = 3 * 28 * 28;
        return java.util.Arrays.copyOfRange(setup.test.x, id * stride, id * stride + stride);
    }

    // ---------------- 特征 ----------------
    static float[] feature(ResNet12 net, String modelId, int id) {
        String key = modelId + ":" + id;
        float[] cached = FEAT_CACHE.get(key);
        if (cached != null) return cached;
        float[] img = id < 0 ? UPLOADS.get(id) : imageOf(id);
        Tensor x = new Tensor(1, 3, 28, 28);
        for (int c = 0; c < 3; c++)
            for (int j = 0; j < 784; j++)
                x.d[c * 784 + j] = (img[c * 784 + j] - setup.mean[c]) / setup.std[c];
        Tensor f = net.features(x);
        float[] out = new float[f.d.length];
        System.arraycopy(f.d, 0, out, 0, out.length);
        FEAT_CACHE.put(key, out);
        return out;
    }

    static synchronized Calibrator calibrator(String modelId, ResNet12 net) {
        Calibrator c = CALIBS.get(modelId);
        if (c != null) return c;
        Dataset base = setup.trainBase();
        java.util.Random r = new java.util.Random(3);
        int n = Math.min(160, base.n);
        float[][] f = new float[n][];
        int stride = 3 * 28 * 28;
        for (int i = 0; i < n; i++) {
            int idx = r.nextInt(base.n);
            Tensor x = new Tensor(1, 3, 28, 28);
            for (int ch = 0; ch < 3; ch++)
                for (int j = 0; j < 784; j++)
                    x.d[ch * 784 + j] = (base.x[idx * stride + ch * 784 + j] - setup.mean[ch]) / setup.std[ch];
            Tensor ft = net.features(x);
            f[i] = new float[ft.d.length];
            System.arraycopy(ft.d, 0, f[i], 0, f[i].length);
        }
        c = new Calibrator(f, false);
        CALIBS.put(modelId, c);
        return c;
    }

    /** 支持集 + 原型 + 查询集特征的前两维主成分，用于界面散点图。 */
    static Map<String, Object> pca(float[][] sup, float[][] proto, float[][] qry) {
        int d = sup[0].length;
        int n = sup.length + proto.length + qry.length;
        float[][] all = new float[n][];
        int k = 0;
        for (float[] v : sup) all[k++] = v;
        for (float[] v : proto) all[k++] = v;
        for (float[] v : qry) all[k++] = v;
        float[] mu = new float[d];
        for (float[] v : all) for (int j = 0; j < d; j++) mu[j] += v[j];
        for (int j = 0; j < d; j++) mu[j] /= n;
        // 幂迭代求第一主成分，然后在去投影后的残差上求第二主成分
        float[] v1 = powerIter(all, mu, null);
        float[] v2 = powerIter(all, mu, v1);
        List<Object> pts = new ArrayList<>();
        boolean[] isProto = new boolean[all.length];
        for (int i = sup.length; i < sup.length + proto.length; i++) isProto[i] = true;
        for (int i = 0; i < all.length; i++) {
            double a = 0, b = 0;
            for (int j = 0; j < d; j++) {
                double t = all[i][j] - mu[j];
                a += t * v1[j];
                b += t * v2[j];
            }
            Map<String, Object> pt = new LinkedHashMap<>();
            pt.put("x", round(a));
            pt.put("y", round(b));
            pt.put("type", isProto[i] ? "proto" : (i < sup.length ? "support" : "query"));
            if (i < sup.length) pt.put("cls", i / Math.max(1, sup.length / 3));
            pts.add(pt);
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("points", pts);
        out.put("nSupport", sup.length);
        out.put("nProto", proto.length);
        return out;
    }

    static float[] powerIter(float[][] all, float[] mu, float[] deflate) {
        int d = mu.length;
        float[] v = new float[d];
        java.util.Random r = new java.util.Random(7);
        for (int i = 0; i < d; i++) v[i] = (float) r.nextGaussian();
        for (int it = 0; it < 40; it++) {
            float[] nv = new float[d];
            for (float[] x : all) {
                double proj = 0;
                for (int j = 0; j < d; j++) proj += (x[j] - mu[j]) * v[j];
                for (int j = 0; j < d; j++) nv[j] += (float) (proj * (x[j] - mu[j]));
            }
            if (deflate != null) {
                double dot = 0;
                for (int j = 0; j < d; j++) dot += nv[j] * deflate[j];
                for (int j = 0; j < d; j++) nv[j] -= (float) (dot * deflate[j]);
            }
            double norm = 0;
            for (float val : nv) norm += (double) val * val;
            norm = Math.sqrt(norm);
            if (norm < 1e-9) break;
            for (int j = 0; j < d; j++) v[j] = (float) (nv[j] / norm);
        }
        return v;
    }

    // ---------------- 静态文件 ----------------
    static void staticFile(HttpExchange ex) throws IOException {
        String path = ex.getRequestURI().getPath();
        if (path.equals("/")) path = "/index.html";
        if (path.contains("..")) { send(ex, 403, "text/plain", "forbidden".getBytes()); return; }
        Path f = webDir.resolve(path.substring(1)).normalize();
        if (!f.startsWith(webDir) || !Files.exists(f)) { send(ex, 404, "text/plain", "not found".getBytes()); return; }
        String ct = path.endsWith(".js") ? "application/javascript; charset=utf-8"
                : path.endsWith(".css") ? "text/css; charset=utf-8"
                : path.endsWith(".svg") ? "image/svg+xml"
                : path.endsWith(".png") ? "image/png"
                : path.endsWith(".jpg") || path.endsWith(".jpeg") ? "image/jpeg"
                : path.endsWith(".json") ? "application/json; charset=utf-8"
                : "text/html; charset=utf-8";
        send(ex, 200, ct, Files.readAllBytes(f));
    }

    static void sendJson(HttpExchange ex, int code, Map<String, Object> m) throws IOException {
        send(ex, code, "application/json; charset=utf-8", Json.write(m).getBytes(StandardCharsets.UTF_8));
    }

    static void send(HttpExchange ex, int code, String ct, byte[] body) throws IOException {
        ex.getResponseHeaders().set("Content-Type", ct);
        ex.getResponseHeaders().set("Cache-Control", "no-store");
        ex.sendResponseHeaders(code, body.length);
        try (OutputStream os = ex.getResponseBody()) { os.write(body); }
    }

    static double num(Object o) { return o instanceof Number n ? n.doubleValue() : Double.parseDouble(String.valueOf(o)); }
    static double round(double v) { return Math.round(v * 10000.0) / 10000.0; }
}
