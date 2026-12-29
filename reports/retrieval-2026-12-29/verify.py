"""Check the committed decisions, generate paired cost/loss tables and audit paper rows."""
from pathlib import Path
import argparse
import csv
import io
import sys
from statistics import fmean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts import retrieval_policies as rules, retrieval_report as report, retrieval_study as study
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha

HEADLINE = ("qwen", "grid", "rp_local", "reversal_split", "blend50", "reuse_low",
            "slate_blend50", "slate_early")


def audit(name):
    root = HERE/name
    summary = read(root/"summary.json")
    rows = read(root/"decisions.json")
    check(file_sha(root/"decisions.json")==summary["decisions_sha256"] and
          file_sha(report.__file__)==summary["analysis_sha256"], "Analysis or decision drift")
    expected = report._aggregate(rows, 6 if name=="main" else 2)
    design = expected.pop("design")
    check(all(summary[k]==v for k,v in expected.items()) and
          all(summary["design"][k]==v for k,v in design.items()), "Changed aggregate")
    if name=="main":
        parents = [HERE/f"pair{i}" for i in range(3)]
        check(summary["merged_reports"]==[file_sha(r/"summary.json") for r in parents]
              and rows==[x for r in parents for x in read(r/"decisions.json")], "Pool mismatch")
    else:
        frozen = read(root/"freeze.json")
        choices = read(root/"choices.json")
        check(frozen["study"]==name and frozen["history"]==study.old.HISTORY and
              frozen["policies"]==list(rules.POLICIES) and frozen["primary"]==rules.PRIMARY and
              frozen["caps"]==[600] and frozen["reserve"]==110 and
              all(file_sha(HERE.parents[1]/k)==v for k,v in frozen["sha256"].items()),
              "Frozen study drift")
        check(file_sha(root/"freeze.json")==choices["freeze"]==summary["inputs"]["freeze.json"]
              and file_sha(root/"choices.json")==summary["choices_sha256"] and
              len(choices["queries"])==summary["physical"]["unique"]["count"] and
              len(choices["traces"])==len(rows) and len(rows)==8*len(rules.POLICIES),
              "Seal mismatch")
        with study.binding(name, frozen["mode"]):
            for r in rows:
                d,i = r["dataset"],r["index"]
                check(r["search_seed"]==study.row(d,i)["seed"] and
                      r["deploy_seed"]==study.row(d,i,True)["seed"] and
                      choices["selected"][d][r["policy"]]==i, "Deployment drift")
    check(summary["deployment"]["deployments"]==len({(r["dataset"],r["index"]) for r in rows}),
          "Deployment count mismatch")
    return summary, rows


def csv_table(groups):
    buf = io.StringIO()
    out = csv.writer(buf,lineterminator="\n")
    out.writerow(["study","width","train_bytes","policy","contexts","test_nats_per_byte",
                  "delta_qwen","delta_grid","delta_grid_low","delta_grid_high","book_wins_vs_grid",
                  "book_ties_vs_grid","book_losses_vs_grid","input_tokens","output_tokens",
                  "train_targets","search_s","deploy_test_s","total_s","usd","overruns","fully_funded"])
    for name,r in groups.items():
        for size,policies in r["panels"].items():
            for policy in rules.POLICIES:
                row=policies[policy]
                a=row["average"]
                g=row["paired"]["grid"]
                out.writerow([name,r["design"]["width"],size,policy,row["contexts"],a["test"],
                              row["paired"]["qwen"]["delta"],g["delta"],*g["bootstrap95"],
                              g["wins"],g["ties"],g["losses"],a["input_tokens"],a["output_tokens"],
                              a["targets"],a["search_s"],a["deploy_s"],a["total_s"],a["usd"],
                              row["over_reserve_count"],row["full_budget_count"]])
    return buf.getvalue()


def paper_row(panel, policy):
    a = panel[policy]["average"]
    return (f"{a['test']:.5f} & {a['input_tokens']+a['output_tokens']:,.0f} & "
            f"{a['total_s']:.1f} & {a['usd']:.5f}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--paper",action="store_true")
    args=parser.parse_args()
    groups={n:audit(n)[0] for n in (*study.STUDIES,"main")}
    table=csv_table(groups)
    path=HERE/"comparison.csv"
    if args.write and not path.exists():
        path.write_text(table)
    check(path.read_text()==table, "Comparison table drift")
    # Width effects must use only the two books tested in both conditions.
    small,large=(groups[k]["panels"]["pooled"] for k in ("pair0","scale"))
    main=groups["main"]["panels"]["pooled"]
    for p in HEADLINE:
        row=paper_row(main,p)
        print(p,row,"matched change vs grid",large[p]["paired"]["grid"]["delta"]-
              small[p]["paired"]["grid"]["delta"])
        if args.paper:
            tex=(HERE.parents[1]/"paper/main.tex").read_text()
            check(row in tex, f"Paper differs for {p}")
    if args.paper:
        for name, label in (("pair0","1.83M"), ("scale","4.48M")):
            panel = groups[name]["panels"]["pooled"]
            values = [f"{panel[policy]['average'][metric]:.5f}" for metric in ("test","usd")
                      for policy in ("qwen","grid","blend50")]
            line = " & ".join([label,*values]) + r" \\ % matched:" + name
            check(line in tex, f"Paper width row differs for {name}")
    from scripts import retrieval_limits_report as limits
    follow = read(HERE/"limits.json")
    digest = follow.pop("csv_sha256")
    check(file_sha(HERE/"limits.csv")==digest and follow==limits.analyze(HERE),
          "Reduced-budget report drift")
    if args.paper:
        for cap,panel in follow["panels"]["pooled"].items():
            scores = [f"{panel[n]['average']['test']:.5f}" for n in
                      ("qwen","grid_full","blend50","slate_blend50","reuse_32")]
            price = f"{panel['reuse_32']['average']['usd']:.5f}"
            line = " & ".join([cap,*scores,price]) + r" \\ % limit:" + cap
            check(line in tex, f"Paper budget row differs for {cap}")
    # Cluster Dickens's two books, then weight the five authors equally.
    for ref in ("qwen","grid","rp_local","reversal_split"):
        delta=main[rules.PRIMARY]["paired"][ref]["by_book"]
        authors={}
        for book,v in delta.items():
            authors.setdefault(study.books.SOURCES[book]["author"],[]).append(v)
        check(len(authors)==5, "Author groups changed")
        print("equal-author sensitivity vs",ref,fmean(fmean(x) for x in authors.values()))


if __name__=="__main__":
    main()
