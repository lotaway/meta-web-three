package com.metawebthree.eventops;

public record DltReplayRequest(String dltTopic, String originalTopic, Integer maxRecords, Boolean dryRun) {
}
