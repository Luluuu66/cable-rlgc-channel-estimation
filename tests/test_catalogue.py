"""Check the published archive, including numbers in the narrative text."""
from html.parser import HTMLParser
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

from scripts import publish, research_progress as progress, run_all
from scripts.report_pages import HTML, RESULTS, read


class Links(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.targets = []
        self.stages = {}
        self.feed(path.read_text(encoding="utf8"))

    def handle_starttag(self, tag, attrs):
        if tag not in ("a", "img"):
            return
        attrs = dict(attrs)
        target = urlsplit(attrs.get("href" if tag == "a" else "src", ""))
        if target.scheme or not target.path:
            return
        name = unquote(target.path)
        self.targets.append(name)
        if "data-stage" in attrs:
            self.stages[attrs["data-stage"]] = name


class CatalogueTests(unittest.TestCase):
    def test_progress_tracks_new_and_partial_reports_without_rewriting_research(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            html = root / "reports/html"
            note = root / progress.NOTE
            for folder in (root/"scripts", root/"experiments/17_sample", html, note.parent):
                folder.mkdir(parents=True)
            for name in ("catalog.html", "research_progress.html"):
                (root/"scripts"/name).write_bytes((publish.ROOT/"scripts"/name).read_bytes())
            before = "# 測試｜研究進度\n\n## 研究全貌\n\n**保留人工判讀**\n\n"
            after = "\n\n尚待複核。\n"
            note.write_text(before + progress.START + "\n" + progress.END + after, encoding="utf8")
            fair = html/"fair3600.html"
            fair.write_text("<body>驗證進行中</body>", encoding="utf8")
            report = html/"17_sample.html"
            page = html / progress.PAGE
            items = {"14_fair_comparison": publish.ITEMS["14_fair_comparison"]}
            with patch.object(publish, "ROOT", root), patch.object(publish, "HTML", html), \
                    patch.object(publish, "ITEMS", items), patch("builtins.print"):
                publish.catalogue()
                self.assertIn(progress.PAGE, Links(html/"index.html").targets)
                self.assertIn("尚無盲測排名", page.read_text(encoding="utf8"))
                self.assertNotIn(report.name, Links(page).targets)
                self.assertIn("預留", note.read_text(encoding="utf8"))
                report.write_text("<title>新實驗</title><body>計算結果</body>", encoding="utf8")
                fair.write_text("<body>盲測已公布</body>", encoding="utf8")
                (note.parent/"fair3600.md").write_text(
                    "|共同 128 維（不含 VMD）|M1|1|1.12|0|0|\n"
                    "|LS-SVM 全輸出（不含 VMD）|M2|1|0.34|0|0|", encoding="utf8")
                publish.catalogue(completed="17_sample")
                synced = [p.read_text(encoding="utf8") for p in (note, page)]
                self.assertTrue(synced[0].startswith(before) and synced[0].endswith(after))
                for content in synced:
                    for value in ("17_sample", "新實驗", "M1 1.12 Ω", "M2 0.34 Ω", "保留人工判讀"):
                        self.assertIn(value, content)
                    self.assertNotIn("尚無盲測排名", content)
                self.assertEqual(Links(page).targets.count(report.name), 1)
                publish.catalogue()
                self.assertEqual(synced, [p.read_text(encoding="utf8") for p in (note, page)])

    @unittest.skipUnless((HTML/"index.html").exists(), "Build the local reports first")
    def test_progress_matches_markdown_and_catalogue(self):
        root = publish.ROOT
        md = (root/progress.NOTE).read_text(encoding="utf8")
        template = (root/"scripts/research_progress.html").read_text(encoding="utf8")
        page = HTML/progress.PAGE
        self.assertEqual(page.read_text(encoding="utf8"), progress.render(md, template))
        home = Links(HTML/"index.html")
        self.assertEqual(home.targets.count(page.name), 1)
        targets = Links(page).targets
        for name in home.stages.values():
            if not name.startswith("pending-"):
                self.assertIn(name, targets)

    def test_new_numbered_experiment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"experiments/16_example"
            folder.mkdir(parents=True)
            for file in ("run.py", "verify.py", "report.py"):
                (folder/file).touch()
            html = root/"reports/html"
            html.mkdir(parents=True)
            with patch.object(run_all, "ROOT", root), patch.object(publish, "HTML", html):
                self.assertEqual(run_all.experiment_steps("16_example"),
                                 ["16_example/run.py","16_example/verify.py","16_example/report.py"])
                self.assertIsNone(run_all.experiment_steps("../16_example"))
                with patch.object(publish, "ITEMS", {}), patch.object(publish, "ROOT", root), patch("builtins.print"):
                    (root/"scripts").mkdir()
                    (root/"scripts/catalog.html").write_text("<!--entries-->", encoding="utf8")
                    publish.catalogue()
                    self.assertTrue(Links(html/"index.html").stages["16_example"].startswith("pending-"))
                    report = html/"16_example.html"
                    report.write_text("<title>新實驗</title><body>測試</body>", encoding="utf8")
                    publish.catalogue()
                    publish.catalogue()
                    self.assertEqual(Links(html/"index.html").stages["16_example"], report.name)
                    self.assertEqual(Links(report).targets, ["index.html"])

    @unittest.skipUnless((HTML/"index.html").exists(), "Build the local reports first")
    def test_reachable_pages_and_return_links(self):
        home = HTML / "index.html"
        links = Links(home)
        self.assertTrue(set(publish.ITEMS) <= links.stages.keys())
        self.assertEqual(len(links.stages), len(set(links.stages.values())))
        queue = [home]
        visited = set()
        while queue:
            page = queue.pop()
            if page in visited:
                continue
            visited.add(page)
            targets = [(page.parent/url).resolve() for url in Links(page).targets]
            if page != home:
                self.assertEqual(targets.count(home), 1, page)
            for path in targets:
                self.assertTrue(path.exists(), (page, path))
                if path.suffix == ".html":
                    queue.append(path)
        for stage, name in links.stages.items():
            if stage in publish.ITEMS and (RESULTS/stage).is_dir() and (RESULTS/stage/"summary.csv").exists():
                self.assertFalse(name.startswith("pending-"), stage)

    @unittest.skipUnless((RESULTS/"01_baseline/paired.csv").exists(), "Requires simulation results")
    def test_narrative_scores(self):
        def check(name, values):
            page = re.sub(r"<script\b.*?</script>", "", (HTML/name).read_text(encoding="utf8"), flags=re.S)
            for value in values:
                self.assertTrue(value in page, (name, value))

        def metric(folder):
            return {r["model"]:float(r["rmse_ohm"]) for r in read(RESULTS/folder/"metrics.csv") if r["split"]=="test"}

        base = metric("01_baseline")
        pairs = read(RESULTS/"01_baseline/paired.csv")
        check("阻抗回歸實驗報告.html", [f'{base[k]:.4f} Ω' for k in ("lssvm","vmd_lssvm")] +
              [f'{float(r["reduction_pct"]):.2f}%' for r in pairs])
        if (RESULTS/"02_ablation/paired.csv").exists():
            ablation = metric("02_ablation")
            check("VMD消融實驗.html", [f'{ablation[k]:.4f} Ω' for k in "DE"] +
                  [f'{100*(1-ablation["E"]/ablation["D"]):.2f}%'])
        if (RESULTS/"04_pca/variance.csv").exists():
            pca = metric("04_pca")
            for name in [publish.MIXED, "統計與PCA特徵融合.html"]:
                if (HTML/name).exists():
                    check(name, [f"{pca[k]:.4f} Ω" for k in ("db","H_db")])
        if (RESULTS/"15_band_mechanism/summary.csv").exists():
            scores = {r["model"]:r for r in read(RESULTS/"15_band_mechanism/summary.csv")}
            check("band-weights.html", [f'{float(scores[k]["inside"]):.3f}' for k in ("A","M_50","E_50")])
            check("length-extrapolation.html", [f'{float(scores["E_50"][key]):.4f}' for key in ("inside","outside")])
            if (HTML/"band-study.html").exists():
                check("band-study.html", [f'{float(scores[k][key]):.4f}' for k in ("A","E_50","P_50","M_50","G_50")
                                          for key in ("inside","outside")])
