package com.metawebthree.common.utils;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.atomic.AtomicInteger;

public class DataBucketMap<Data> {
    private final Map<Data, Integer> dataMap = new ConcurrentHashMap<>();
    private final Map<Data, AtomicInteger> activeConnections = new ConcurrentHashMap<>();
    private final AtomicInteger pos = new AtomicInteger(0);

    public synchronized Integer add(Data data, Integer weight) {
        activeConnections.computeIfAbsent(data, key -> new AtomicInteger());
        return dataMap.put(data, weight);
    }

    public synchronized Integer remove(Data data) {
        AtomicInteger active = activeConnections.get(data);
        if (active == null || active.get() == 0) activeConnections.remove(data, active);
        return dataMap.remove(data);
    }

    public Data choose(BucketChooseMethod bucketChooseMethod) {
        return switch (bucketChooseMethod) {
            case BY_ROUND_ROBIN -> chooseByRoundRobin();
            case BY_RANDOM -> chooseByRandom();
            case BY_WEIGHT_ROUND_ROBIN -> chooseByWeightRoundBin();
            case BY_WEIGHT_RANDOM -> chooseByWeightRandom();
            case BY_LEAST_CONNECTS -> chooseByLeastConnection();
            default -> chooseByRoundRobin();
        };
    }

    public Data chooseByRoundRobin() {
        List<Data> snapshot = new ArrayList<>(dataMap.keySet());
        if (snapshot.isEmpty()) {
            return null;
        }
        int index = Math.floorMod(pos.getAndIncrement(), snapshot.size());
        return snapshot.get(index);
    }

    public Data chooseByRandom() {
        List<Data> snapshot = new ArrayList<>(dataMap.keySet());
        if (snapshot.isEmpty()) {
            return null;
        }
        int chosenPos = ThreadLocalRandom.current().nextInt(snapshot.size());
        return snapshot.get(chosenPos);
    }

    public Data chooseByWeightRoundBin() {
        List<Data> weightedSnapshot = buildWeightedSnapshot();
        if (weightedSnapshot.isEmpty()) {
            return null;
        }
        int index = Math.floorMod(pos.getAndIncrement(), weightedSnapshot.size());
        return weightedSnapshot.get(index);
    }

    public Data chooseByWeightRandom() {
        List<Data> weightedSnapshot = buildWeightedSnapshot();
        if (weightedSnapshot.isEmpty()) {
            return null;
        }
        int chosenPos = ThreadLocalRandom.current().nextInt(weightedSnapshot.size());
        return weightedSnapshot.get(chosenPos);
    }

    private List<Data> buildWeightedSnapshot() {
        List<Data> weightedSnapshot = new ArrayList<>();
        for (Map.Entry<Data, Integer> entry : dataMap.entrySet()) {
            Integer weight = entry.getValue();
            if (weight == null || weight <= 0) {
                continue;
            }
            for (int i = 0; i < weight; i++) {
                weightedSnapshot.add(entry.getKey());
            }
        }
        return weightedSnapshot;
    }

    public synchronized Data chooseByLeastConnection() {
        Data selected = null;
        int minimumConnections = Integer.MAX_VALUE;

        for (Data data : dataMap.keySet()) {
            AtomicInteger active = activeConnections.computeIfAbsent(data, key -> new AtomicInteger());
            int connections = active.get();
            if (connections < minimumConnections) {
                minimumConnections = connections;
                selected = data;
            }
        }

        if (selected != null) {
            activeConnections.get(selected).incrementAndGet();
        }
        return selected;
    }

    public synchronized void release(Data data) {
        AtomicInteger active = activeConnections.get(data);
        if (active == null) return;
        int remaining = active.updateAndGet(connections -> Math.max(0, connections - 1));
        if (remaining == 0 && !dataMap.containsKey(data)) activeConnections.remove(data, active);
    }
}
