package com.metawebthree.common.utils;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.lang.reflect.Field;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;

import org.junit.jupiter.api.Test;

class DataBucketMapTest {

    @Test
    void chooseByRoundRobin_shouldReturnInsertedElement() {
        DataBucketMap<String> bucketMap = new DataBucketMap<>();
        bucketMap.add("A", 1);

        String chosen = bucketMap.chooseByRoundRobin();

        assertEquals("A", chosen);
    }

    @Test
    void chooseByWeightRoundBin_shouldPreferWeightedData() {
        DataBucketMap<String> bucketMap = new DataBucketMap<>();
        bucketMap.add("A", 0);
        bucketMap.add("B", 3);

        for (int i = 0; i < 5; i++) {
            assertEquals("B", bucketMap.chooseByWeightRoundBin());
        }
    }

    @Test
    void chooseByLeastConnection_shouldReturnNullWhenEmpty() {
        DataBucketMap<String> bucketMap = new DataBucketMap<>();

        assertNull(bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS));
    }

    @Test
    void chooseByLeastConnection_shouldBalanceActiveConnectionsAndRelease() {
        DataBucketMap<String> bucketMap = new DataBucketMap<>();
        bucketMap.add("A", 1);
        bucketMap.add("B", 1);

        String first = bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS);
        String second = bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS);

        assertNotNull(first);
        assertNotNull(second);
        assertNotEquals(first, second);

        bucketMap.release(first);

        assertEquals(first, bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS));
    }

    @Test
    void release_shouldNotDecrementBelowZero() {
        DataBucketMap<String> bucketMap = new DataBucketMap<>();
        bucketMap.add("A", 1);
        bucketMap.add("B", 1);

        String selected = bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS);
        String other = selected.equals("A") ? "B" : "A";

        bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS);
        bucketMap.release(selected);
        bucketMap.release(selected);
        bucketMap.release(selected);

        assertEquals(0, activeConnectionCount(bucketMap, selected));
        assertEquals(selected, bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS));
    }

    @Test
    void removeAndReAdd_shouldPreserveOutstandingLeaseUntilReleased() {
        DataBucketMap<String> bucketMap = new DataBucketMap<>();
        bucketMap.add("A", 1);
        bucketMap.add("B", 1);

        String leased = bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS);
        String other = leased.equals("A") ? "B" : "A";

        bucketMap.remove(leased);
        bucketMap.add(leased, 1);

        assertEquals(other, bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS));

        bucketMap.release(leased);

        assertEquals(leased, bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS));
        bucketMap.release(other);
        bucketMap.release(leased);
    }

    @Test
    void chooseByLeastConnection_shouldBalanceConcurrentSelections() throws Exception {
        DataBucketMap<String> bucketMap = new DataBucketMap<>();
        bucketMap.add("A", 1);
        bucketMap.add("B", 1);
        bucketMap.add("C", 1);

        ExecutorService executor = Executors.newFixedThreadPool(8);
        try {
            List<Callable<String>> tasks = new ArrayList<>();
            for (int i = 0; i <  90; i++) {
                tasks.add(() -> bucketMap.choose(BucketChooseMethod.BY_LEAST_CONNECTS));
            }

            List<Future<String>> futures = executor.invokeAll(tasks);
            List<String> selected = new ArrayList<>();
            for (Future<String> future : futures) {
                selected.add(future.get(5, TimeUnit.SECONDS));
            }

            Map<String, Long> counts = selected.stream()
                .collect(Collectors.groupingBy(value -> value, Collectors.counting()));

            assertEquals(Set.of("A", "B", "C"), counts.keySet());
            assertTrue(counts.values().stream().mapToLong(Long::longValue).max().orElseThrow()
                - counts.values().stream().mapToLong(Long::longValue).min().orElseThrow() <= 1);

            selected.forEach(bucketMap::release);
        } finally {
            executor.shutdownNow();
        }
    }

    @SuppressWarnings("unchecked")
    private int activeConnectionCount(DataBucketMap<String> bucketMap, String data) throws Exception {
        Field field = DataBucketMap.class.getDeclaredField("activeConnections");
        field.setAccessible(true);
        Map<String, AtomicInteger> activeConnections = (Map<String, AtomicInteger>) field.get(bucketMap);
        return activeConnections.get(data).get();
    }

    @Test
    void chooseByRoundRobin_shouldBeThreadSafe() throws Exception {
        DataBucketMap<String> bucketMap = new DataBucketMap<>();
        bucketMap.add("A", 1);
        bucketMap.add("B", 1);

        ExecutorService executor = Executors.newFixedThreadPool(8);
        try {
            List<Callable<String>> tasks = new ArrayList<>();
            for (int i = 0; i < 200; i++) {
                tasks.add(() -> bucketMap.chooseByRoundRobin());
            }

            List<Future<String>> futures = executor.invokeAll(tasks);
            for (Future<String> future : futures) {
                String chosen = future.get(5, TimeUnit.SECONDS);
                assertNotNull(chosen);
                assertTrue(Set.of("A", "B").contains(chosen));
            }
        } finally {
            executor.shutdownNow();
        }
    }
}
