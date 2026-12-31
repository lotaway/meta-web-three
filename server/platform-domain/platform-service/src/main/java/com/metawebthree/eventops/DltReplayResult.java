package com.metawebthree.eventops;

import java.util.List;

public record DltReplayResult(String dltTopic, String originalTopic, boolean dryRun,
                              int selectedCount, int replayedCount, List<DltReplayRecord> records) {
}
