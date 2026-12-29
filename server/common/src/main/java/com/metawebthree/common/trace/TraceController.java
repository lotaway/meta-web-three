package com.metawebthree.common.trace;

import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;

@RestController
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnMissingBean(TraceController.class)
@ConditionalOnProperty(prefix = "meta.common.features.trace", name = "enabled", havingValue = "true")
@RequestMapping("/trace")
public class TraceController {
    
    @Autowired
    private DistributedTraceService traceService;

    @GetMapping("/{traceId}")
    public ResponseEntity<?> getTraceRecords(@PathVariable("traceId") String traceId) {
        List<TraceRecord> records = traceService.getTraceRecords(traceId);
        return ResponseEntity.ok(records);
    }

    @GetMapping("/{traceId}/analysis")
    public ResponseEntity<?> analyzeTrace(@PathVariable("traceId") String traceId) {
        BottleneckAnalysis analysis = traceService.analyzeBottlenecks(traceId);
        return ResponseEntity.ok(analysis);
    }

    @GetMapping("/{traceId}/root-cause")
    public ResponseEntity<?> rootCauseAnalysis(@PathVariable("traceId") String traceId) {
        RootCauseAnalysis analysis = traceService.performRootCauseAnalysis(traceId);
        return ResponseEntity.ok(analysis);
    }

    @GetMapping("/current")
    public ResponseEntity<?> getCurrentTraceId() {
        String traceId = traceService.getTraceId();
        
        Map<String, String> result = Map.of(
            "traceId", traceId,
            "timestamp", String.valueOf(System.currentTimeMillis())
        );
        
        return ResponseEntity.ok(result);
    }

    @GetMapping("/recent")
    public ResponseEntity<?> getRecentTraces(
            @RequestParam(value = "limit", defaultValue = "20") int limit) {
        List<String> traceIds = traceService.getRecentTraceIds(limit);
        return ResponseEntity.ok(traceIds);
    }

    @GetMapping("/bottlenecks")
    public ResponseEntity<?> getBottlenecks(
            @RequestParam(value = "minDurationMs", defaultValue = "3000") long minDurationMs,
            @RequestParam(value = "limit", defaultValue = "50") int limit) {
        
        List<TraceRecord> slowSpans = traceService.getSlowSpans(minDurationMs);
        
        if (slowSpans.size() > limit) {
            slowSpans = slowSpans.subList(0, limit);
        }
        
        return ResponseEntity.ok(Map.of(
            "minDurationMs", minDurationMs,
            "count", slowSpans.size(),
            "bottlenecks", slowSpans
        ));
    }

    @GetMapping("/topology")
    public ResponseEntity<?> getServiceTopology() {
        ServiceTopology topology = traceService.buildServiceTopology();
        return ResponseEntity.ok(topology);
    }
}
