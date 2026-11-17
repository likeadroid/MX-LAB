# Code signing policy

Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

Only the Windows executable of MX-LAB (`MX-LAB-<version>-windows-x64.exe`) is signed. It is built by the
[GitHub Actions workflow](.github/workflows/ci.yml) of this repository from the public source code, with
FFmpeg and libmpv downloaded at pinned versions and checked against their SHA-256 hashes
([packaging/windows-deps.ps1](packaging/windows-deps.ps1)). Nothing built outside this workflow is signed.

## Team roles

- Committers and reviewers: [likeadroid](https://github.com/likeadroid)
- Approvers: [likeadroid](https://github.com/likeadroid)

Every signing request for a release is approved manually by an approver.

## Privacy policy

This program will not transfer any information to other networked systems unless specifically requested
by the user or the person installing or operating it.

MX-LAB works offline: the video analysis, the music detection and the MIDI transcription run on the
user's computer. The project files are written next to the videos, and caches in the user's local
application folder.
