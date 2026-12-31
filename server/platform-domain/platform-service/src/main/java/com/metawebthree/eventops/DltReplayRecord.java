package com.metawebthree.eventops;

import java.util.List;

public record DltReplayRecord(int partition, long offset, String key, int payloadLength,
                              String payloadHash, List<String> originalHeaders) {
}
