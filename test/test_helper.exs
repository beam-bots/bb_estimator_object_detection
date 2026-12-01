# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

# The first OpenCV call in a fresh VM loads its libraries, which can take
# longer than assert_receive's default bound on a busy machine.
ExUnit.start(capture_log: true, assert_receive_timeout: 5_000)
