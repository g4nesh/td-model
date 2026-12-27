from scripts import portfolio_cross as cross, portfolio_run as pr


def test_joint_holdout_control_and_numerical_paths():
    model = cross.fit()
    panels, rows = cross.design("F")
    assert len(rows)==64 and len(panels)==16
    assert len({r["seed"] for r in rows.values()})==16
    assert set(r["dataset"] for r in rows.values())=={"wealth", "quijote"}
    assert set(r["architecture"] for r in rows.values())==set(cross.pe.ARCH)
    for ids in panels.values():
        assert sorted(rows[i]["lr"] for i in ids)==list(pr.RATES)
        assert all(rows[i]["steps"]==8000 for i in ids)
        panel = {i:dict(train=[5.7,2.2,1.9,1.8,1.7],validation=[5.7,2.3,2.,1.91,1.93+.02*j],
                        **{k:rows[i][k] for k in pr.gf.INPUT_KEYS-{"train","validation"}})
                 for j,i in enumerate(ids)}
        orders, estimates=cross.rank(model,panel,rows[ids[0]]["architecture"])
        assert len(orders)==80 and all(sorted(v)==ids for v in orders.values())
        assert orders["traj_progress"]==sorted(ids,key=lambda i:estimates[i]["paths"]["traj_progress"][-1])
        assert orders["progress_plus_rp_local"][0]==orders["traj_progress"][0]
