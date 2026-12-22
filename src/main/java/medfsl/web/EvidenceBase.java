package medfsl.web;

import medfsl.util.Json;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 超小型本地证据库：JSON 文档 + 中英文字符 n-gram BM25。
 * 仅用于课程演示，为界面提供可追溯的方法说明，不承担医学知识库职责。
 */
public final class EvidenceBase {
    private static final Pattern TOKEN = Pattern.compile("[\\p{IsHan}]+|[a-z0-9_]+");
    private static final List<Map<String, Object>> DOCS = new ArrayList<>();
    private static final List<List<String>> TOKENS = new ArrayList<>();
    private static final Map<String, Integer> DF = new HashMap<>();
    private static double avgLen = 1;
    private static Path source = null;

    private EvidenceBase() {}

    @SuppressWarnings("unchecked")
    public static synchronized void load(Path path) throws Exception {
        DOCS.clear(); TOKENS.clear(); DF.clear();
        Object parsed = Json.parse(Files.readString(path, StandardCharsets.UTF_8));
        List<Object> raw = (List<Object>) parsed;
        int total = 0;
        for (Object o : raw) {
            Map<String, Object> m = (Map<String, Object>) o;
            DOCS.add(m);
            String joined = String.valueOf(m.get("title")) + " " + m.get("claim") + " " + m.get("text")
                    + " " + m.get("citation") + " " + tags(m.get("tags"));
            List<String> ts = tokenize(joined);
            TOKENS.add(ts);
            total += ts.size();
            for (String t : new LinkedHashSet<>(ts)) DF.merge(t, 1, Integer::sum);
        }
        avgLen = DOCS.isEmpty() ? 1 : (double) total / DOCS.size();
        source = path;
    }

    public static int size() { return DOCS.size(); }
    public static int totalTokens() { return TOKENS.stream().mapToInt(List::size).sum(); }

    public static List<Map<String, Object>> all() {
        List<Map<String, Object>> out = new ArrayList<>();
        for (Map<String, Object> d : DOCS) out.add(new LinkedHashMap<>(d));
        return out;
    }

    /** 返回若干带归一化分数的检索证据；分数只表示词面相关性，不代表真值或临床证据等级。 */
    public static List<Map<String, Object>> search(String query, int k) {
        List<Map<String, Object>> out = new ArrayList<>();
        if (query == null || query.isBlank() || DOCS.isEmpty()) return out;
        List<String> qs = new ArrayList<>(new LinkedHashSet<>(tokenize(query)));
        double[] score = new double[DOCS.size()];
        int n = DOCS.size();
        for (String q : qs) {
            Integer df = DF.get(q);
            if (df == null) continue;
            double idf = Math.log(1 + (n - df + 0.5) / (df + 0.5));
            for (int i = 0; i < n; i++) {
                List<String> ds = TOKENS.get(i);
                int tf = 0;
                for (String t : ds) if (t.equals(q)) tf++;
                if (tf == 0) continue;
                double dl = ds.size();
                score[i] += idf * (tf * 1.5) / (tf + 0.75 * (1 - 0.65 + 0.65 * dl / avgLen));
            }
        }
        List<Integer> idx = new ArrayList<>();
        for (int i = 0; i < n; i++) if (score[i] > 0) idx.add(i);
        idx.sort((a, b) -> Double.compare(score[b], score[a]));
        double max = idx.isEmpty() ? 1 : Math.max(1e-9, score[idx.get(0)]);
        for (int r = 0; r < Math.min(k, idx.size()); r++) {
            int i = idx.get(r);
            Map<String, Object> e = new LinkedHashMap<>(DOCS.get(i));
            e.put("score", Math.round(score[i] / max * 1000.0) / 1000.0);
            e.put("rank", r + 1);
            out.add(e);
        }
        return out;
    }

    private static String tags(Object raw) {
        if (raw instanceof List<?> l) {
            StringBuilder b = new StringBuilder();
            for (Object o : l) b.append(' ').append(o);
            return b.toString();
        }
        return String.valueOf(raw);
    }

    private static List<String> tokenize(String s) {
        List<String> out = new ArrayList<>();
        Matcher m = TOKEN.matcher(s.toLowerCase(Locale.ROOT));
        while (m.find()) {
            String x = m.group();
            boolean han = x.codePoints().anyMatch(c -> Character.UnicodeScript.of(c) == Character.UnicodeScript.HAN);
            if (han) {
                int cp = x.codePointCount(0, x.length());
                if (cp == 1) out.add(x);
                else {
                    int[] cps = x.codePoints().toArray();
                    for (int i = 0; i + 1 < cps.length; i++) out.add(new String(cps, i, 2));
                }
            } else if (x.length() >= 2) out.add(x);
        }
        return out;
    }
}
