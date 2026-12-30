package com.metawebthree.mes.infrastructure.mqtt;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.HashMap;
import java.util.Map;

public class FileCommandExecutionJournal implements CommandExecutionJournal {

    private final Path journalPath;
    private final ObjectMapper objectMapper;
    private final Map<String, Entry> entries = new HashMap<>();

    public FileCommandExecutionJournal(Path journalPath, ObjectMapper objectMapper) {
        this.journalPath = journalPath.toAbsolutePath().normalize();
        this.objectMapper = objectMapper;
        load();
    }

    @Override
    public synchronized Entry find(String commandCode) {
        return entries.get(commandCode);
    }

    @Override
    public synchronized void save(Entry entry) {
        try {
            Files.createDirectories(journalPath.getParent());
            byte[] bytes = (objectMapper.writeValueAsString(entry) + System.lineSeparator())
                    .getBytes(StandardCharsets.UTF_8);
            try (FileChannel channel = FileChannel.open(
                    journalPath,
                    StandardOpenOption.CREATE,
                    StandardOpenOption.WRITE,
                    StandardOpenOption.APPEND);
                 FileLock ignored = channel.lock()) {
                ByteBuffer buffer = ByteBuffer.wrap(bytes);
                while (buffer.hasRemaining()) channel.write(buffer);
                channel.force(true);
            }
            entries.put(entry.commandCode(), entry);
        } catch (IOException exception) {
            throw new IllegalStateException("Unable to persist edge command execution", exception);
        }
    }

    private void load() {
        if (!Files.exists(journalPath)) return;
        try {
            for (String line : Files.readAllLines(journalPath, StandardCharsets.UTF_8)) {
                if (line.isBlank()) continue;
                Entry entry = objectMapper.readValue(line, Entry.class);
                entries.put(entry.commandCode(), entry);
            }
        } catch (IOException exception) {
            throw new IllegalStateException("Unable to load edge command execution journal", exception);
        }
    }
}
