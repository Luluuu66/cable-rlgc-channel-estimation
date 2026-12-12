from run_all import STAGES, execute

if __name__ == "__main__":
    execute(
        [
            s.split()[0]
            for cmds in STAGES.values()
            for s in cmds
            if s.split()[0].endswith(("report.py", "build.py")) and "verify" not in s
        ]
    )
    from publish import publish

    publish()
