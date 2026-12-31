# Contributing to DIST.org

[Try the website](https://dist.org/) · [Check open issues](https://github.com/dist/dist.org/issues) · [Read the project log](docs/project/DEVLOG.md)

## Report what happened

Choose an [issue form](https://github.com/dist/dist.org/issues/new/choose). Include the public page, browser, steps, expected result and actual result. Use fictional inputs. Keep personal information, credentials and unpublished material out of reports.

## Propose a change

1. Work on one behavior at a time. Edit the files under `public/` and preserve attribution.
2. Follow [Run locally](README.md#run-locally). Reproduce the original behavior, make the change and repeat it.
3. Run `python tools/check.py`. Check wide and narrow layouts and try the controls using a keyboard.
4. Explain what changed, attach relevant before and after screenshots and record outstanding limits.

## Release checklist

Update [the changelog](CHANGELOG.md) and project records. Package only the reviewed public tree. Record SHA-256 values for its files and the ZIP. Verify the unpacked site and tag the tested commit. Begin the [release notes](docs/releases/v1.0.0.md) with a direct download and one task visitors can try. Keep GitHub publication and website deployment separate.
