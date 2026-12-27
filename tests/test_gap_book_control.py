from scripts.gap_book_control import cross_book


def test_opposite_book_is_source_and_fixed_scores_select_finalist():
    panels = {book:[book+str(i) for i in range(4)] for book in ("A","B")}
    rows = {rid:dict(dataset=book,lr=i+1,schedule="cosine") for book,ids in panels.items()
            for i,rid in enumerate(ids)}
    plan = dict(rows=rows,panels=panels)
    fixed = dict(zip(rows,[3.,1.,2.,4.,1.,2.,3.,4.]))
    dense = dict(zip(rows,[1.,2.,3.,4.,4.,3.,2.,1.]))
    one = cross_book(plan,fixed,dense,1,())["panels"]["A"]
    assert one["source_runs"] == panels["B"] and one["finalists"] == ["A0"]
    two = cross_book(plan,fixed,dense,2,())["panels"]["A"]
    assert two["finalists"] == ["A0","A1"] and two["chosen"] == "A1" and two["dense_regret"] == 1.
    fixed["A3"] = 0.
    assert cross_book(plan,fixed,dense,2,())["panels"]["A"]["finalists"] == two["finalists"]
