# HFO patch and simulator notices

**Modification notice.** Fleet MARL modified the eleven files listed below
for the diagnostic build recorded on 26 December 2026 UTC. In the source ZIP,
`controls/hfo/pinned.patch` carries these changes. The [source lock](sources.json)
identifies the exact upstream revisions, archive hashes and patch hash.
Keep this notice and the accompanying license texts with the patch.

Copyright (c) 2026 sami-mourad (GitHub) for Fleet MARL's original additions.
Those additions are available separately under the [project MIT license](../../LICENSE)
to the extent owned by the author. Upstream code, including context and
removed lines in the patch, retains its own terms. The modified dependency
portions are distributed as described below.

## Half Field Offense

[LARG/HFO](https://github.com/LARG/HFO/tree/b8b2a1d462823c6732f4d5581aa7fe2e371d55cb)
uses the [MIT license](HFO-LICENSE).
Copyright (c) 2015 Samuel Barrett and Matthew Hausknecht.

| Modified file | Change |
| --- | --- |
| `HFO/CMakeLists.txt` | Use the two pinned sibling source trees. |
| `HFO/src/feature_extractor.cpp` | Include the standard limits header. |
| `HFO/src/agent.h` | Expose the requested action for tracing. |
| `HFO/src/HFO.cpp` | Read the side and trace step timing, depth and status. |
| `HFO/src/HFO.hpp` | Declare trace, cycle and side accessors. |
| `HFO/hfo/hfo_c_wrapper.h` | Expose cycle and side through the C interface. |

## librcsc and rcssserver

The librcsc and rcssserver portions of the patch, including modifications,
are distributed under the [GNU Lesser General Public License version 3](licenses/LGPL-3.0.txt).
It incorporates the [GNU General Public License version 3](licenses/GPL-3.0.txt)
with additional permissions. Both pinned dependencies supply the same
`COPYING.LESSER` text. The file notices below retain the original version
options. For `addr.cpp` this distribution uses version 3 under its express
later-version option. The server build file has no separate license header.
We apply the project license to that portion.

[mhauskn/librcsc](https://github.com/mhauskn/librcsc/tree/d2227580bdb56c4a6bee2b7f020b1bd2c52f4612)

| Modified file | Upstream notice | Change |
| --- | --- | --- |
| `librcsc/rcsc/common/basic_client.cpp` | Copyright (C) Hidehisa AKIYAMA. LGPL v3 or later. | Trace outgoing commands with monotonic timestamps. |

[mhauskn/rcssserver](https://github.com/mhauskn/rcssserver/tree/82212ee4523f21038ae8263c2bb598a604a55171)

| Modified file | Upstream notice | Change |
| --- | --- | --- |
| `rcssserver/CMakeLists.txt` | Project LGPL v3. | Select C++11. |
| `rcssserver/src/rule.cpp` | Copyright (C) 2002 by The RoboCup Soccer Server Maintenance Group. LGPL v3 or later. | Fix stream formatting calls. |
| `rcssserver/rcssbase/net/addr.cpp` | Copyright (C) 2003 by The RoboCup Soccer Server Maintenance Group. LGPL v2 or later. | Bind the default address to loopback. |
| `rcssserver/src/player.cpp` | Copyright (C) 2001, 2002 by The RoboCup Soccer Server Maintenance Group. LGPL v3 or later. | Trace command receipt, parsing, busy state and action counters. |

These components come WITHOUT ANY WARRANTY, including the implied warranties
of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the enclosed
licenses for the complete terms.

## Simulator output

The HFO evidence contains simulator-generated configuration and log text.
The original MIT grant for Fleet MARL excludes third-party text. Preserve
the upstream banners in the recorded client and server output.

```text
librcsc 4.1.0
Copyright 2000 - 2007. Hidehisa Akiyama.
Copyright 2007 - 2011. Hidehisa Akiyama and Hiroki Shimora
All rights reserved.

rcssserver-15.2.2
Copyright (C) 1995, 1996, 1997, 1998, 1999 Electrotechnical Laboratory.
2000 - RoboCup Soccer Simulator Maintenance Group.
```

See `docs/hfo-build.md` in the source ZIP for local reconstruction.
The release excludes complete upstream archives, native binaries and
toolchain packages. Review the terms for all linked and bundled components
before redistributing a native build.
