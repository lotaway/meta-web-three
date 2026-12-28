package com.metawebthree.aiwarehouse.interfaces.controller;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.aiwarehouse.application.command.AIWarehouseCommandService;
import com.metawebthree.aiwarehouse.application.query.AIWarehouseQueryService;
import com.metawebthree.aiwarehouse.domain.entity.WarehouseCapability;
import com.metawebthree.aiwarehouse.infrastructure.client.AIRequest;
import com.metawebthree.aiwarehouse.infrastructure.router.FallbackRouter;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/ai-warehouse")
public class AIWarehouseController {

    private final AIWarehouseCommandService commandService;
    private final AIWarehouseQueryService queryService;
    private final FallbackRouter fallbackRouter;
    private final ObjectMapper objectMapper;

    public AIWarehouseController(
            AIWarehouseCommandService commandService,
            AIWarehouseQueryService queryService,
            FallbackRouter fallbackRouter,
            ObjectMapper objectMapper) {
        this.commandService = commandService;
        this.queryService = queryService;
        this.fallbackRouter = fallbackRouter;
        this.objectMapper = objectMapper;
    }

    @GetMapping("/capabilities")
    public ResponseEntity<?> listCapabilities(
            @RequestParam(required = false) Boolean enabled,
            @RequestParam(required = false) String type) {
        List<?> capabilities = resolveCapabilities(enabled, type);
        return ResponseEntity.ok(capabilities);
    }

    private List<?> resolveCapabilities(Boolean enabled, String type) {
        if (type != null && !type.isEmpty()) return queryService.getCapabilitiesByType(type);
        if (Boolean.TRUE.equals(enabled)) return queryService.getAllEnabledCapabilities();
        return queryService.getAllCapabilities();
    }

    @GetMapping("/capabilities/{id}")
    public ResponseEntity<?> getCapability(@PathVariable String id) {
        var capability = queryService.getCapability(id);
        return capability == null ? ResponseEntity.notFound().build() : ResponseEntity.ok(capability);
    }

    @PostMapping("/capabilities")
    public ResponseEntity<Map<String, Object>> createCapability(@RequestBody Map<String, Object> body) {
        String capabilityId = (String) body.get("capabilityId");
        commandService.registerCapability(
            capabilityId,
            (String) body.get("capabilityName"),
            (String) body.get("type"),
            (String) body.get("endpoint"),
            (String) body.get("fallbackType"),
            (String) body.get("fallbackConfig")
        );
        return ResponseEntity.ok(Map.of("capabilityId", capabilityId));
    }

    @PutMapping("/capabilities/{id}")
    public ResponseEntity<Void> updateCapability(
            @PathVariable String id,
            @RequestBody Map<String, Object> body) {
        commandService.updateCapability(
            id,
            (String) body.get("endpoint"),
            (String) body.get("fallbackType"),
            (String) body.get("fallbackConfig")
        );
        return ResponseEntity.ok().build();
    }

    @PutMapping("/capabilities/{id}/enable")
    public ResponseEntity<Void> toggleCapability(
            @PathVariable String id,
            @RequestBody Map<String, Object> body) {
        if (Boolean.TRUE.equals(body.get("enabled"))) {
            commandService.enableCapability(id);
        } else {
            commandService.disableCapability(id);
        }
        return ResponseEntity.ok().build();
    }

    @DeleteMapping("/capabilities/{id}")
    public ResponseEntity<Void> deleteCapability(@PathVariable String id) {
        commandService.removeCapability(id);
        return ResponseEntity.ok().build();
    }

    @GetMapping("/stats")
    public ResponseEntity<?> getStatistics() {
        return ResponseEntity.ok(queryService.getStatistics());
    }

    @GetMapping("/warehouse/{warehouseId}/location-recommendation")
    public ResponseEntity<?> getLocationRecommendation(
            @PathVariable Long warehouseId,
            @RequestParam Map<String, String> params) {
        return routeFeature(WarehouseCapability.LOCATION_RECOMMENDATION, warehouseId, params, "recommendations");
    }

    @GetMapping("/warehouse/{warehouseId}/demand-forecast")
    public ResponseEntity<?> getDemandForecast(
            @PathVariable Long warehouseId,
            @RequestParam Map<String, String> params) {
        return routeFeature(WarehouseCapability.DEMAND_FORECASTING, warehouseId, params, "forecasts");
    }

    @GetMapping("/warehouse/{warehouseId}/restock-suggestion")
    public ResponseEntity<?> getRestockSuggestion(
            @PathVariable Long warehouseId,
            @RequestParam Map<String, String> params) {
        return routeFeature(WarehouseCapability.RESTOCK_SUGGESTION, warehouseId, params, "suggestions");
    }

    @GetMapping("/warehouse/{warehouseId}/anomaly-detection")
    public ResponseEntity<?> detectAnomalies(
            @PathVariable Long warehouseId,
            @RequestParam Map<String, String> params) {
        return routeFeature(WarehouseCapability.ANOMALY_DETECTION, warehouseId, params, "anomalies");
    }

    private ResponseEntity<?> routeFeature(
            WarehouseCapability capability,
            Long warehouseId,
            Map<String, String> params,
            String responseKey) {
        if (warehouseId == null || warehouseId <= 0) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "A positive warehouse ID is required");
        }
        String payload = serializeRequest(warehouseId, params);
        var result = fallbackRouter.route(capability, new AIRequest(capability.getCapabilityId(), payload));
        if (!result.isSuccess()) {
            String error = result.getError() == null ? "AI warehouse request failed" : result.getError();
            return ResponseEntity.status(HttpStatus.SERVICE_UNAVAILABLE).body(Map.of("error", error));
        }
        return ResponseEntity.ok(Map.of(responseKey, parseResult(result.getData())));
    }

    private String serializeRequest(Long warehouseId, Map<String, String> params) {
        Map<String, Object> payload = new LinkedHashMap<>(params);
        payload.put("warehouseId", warehouseId);
        try {
            return objectMapper.writeValueAsString(payload);
        } catch (JsonProcessingException error) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Unable to serialize AI request", error);
        }
    }

    private JsonNode parseResult(String data) {
        try {
            JsonNode result = objectMapper.readTree(data);
            if (result == null) {
                throw new ResponseStatusException(HttpStatus.BAD_GATEWAY, "AI provider returned an empty response");
            }
            return result;
        } catch (JsonProcessingException error) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY, "AI provider returned invalid JSON", error);
        }
    }
}
