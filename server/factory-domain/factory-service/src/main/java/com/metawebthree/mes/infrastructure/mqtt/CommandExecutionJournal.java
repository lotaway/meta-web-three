package com.metawebthree.mes.infrastructure.mqtt;

public interface CommandExecutionJournal {

    Entry find(String commandCode);

    void save(Entry entry);

    record Entry(
            String commandCode,
            String equipmentCode,
            String commandFingerprint,
            String status,
            String resultMessage) {
    }
}
