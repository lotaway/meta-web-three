package com.metawebthree.ai.infrastructure.rpc;

import java.time.LocalDate;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

import org.apache.dubbo.config.annotation.DubboService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.web.client.RestClient;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.forecasting.application.command.ForecastingCommandService;
import com.metawebthree.forecasting.application.query.ForecastingQueryService;
import com.metawebthree.forecasting.domain.entity.SalesForecast;

import com.metawebthree.common.generated.rpc.AICapabilityRequest;
import com.metawebthree.common.generated.rpc.AICapabilityResponse;
import com.metawebthree.common.generated.rpc.AICapabilityService;

/**
 * Dubbo provider that makes the existing ai-service the single internal AI
 * capability outlet. Internal callers (factory-service, ai-warehouse-service)
 * reach AI capabilities via {@link AICapabilityService} over Dubbo instead of
 * hard-coded HTTP endpoints.
 *
 * <p>Forecasting capabilities are executed directly by this service's application
 * layer. Other configured AI runtimes are external systems and use HTTP only
 * when their endpoints are explicitly configured.</p>
 */
@DubboService
public class AICapabilityServiceImpl implements AICapabilityService {

    private static final Logger log = LoggerFactory.getLogger(AICapabilityServiceImpl.class);

    private final RestClient restClient;
    private final ObjectMapper objectMapper;
    private final ForecastingCommandService forecastingCommandService;
    private final ForecastingQueryService forecastingQueryService;

    @Value("${ai.capabilities.forecasting.base-url:}")
    private String forecastingBaseUrl;
    @Value("${ai.capabilities.location.base-url:}")
    private String locationBaseUrl;
    @Value("${ai.capabilities.anomaly.base-url:}")
    private String anomalyBaseUrl;
    @Value("${ai.capabilities.recommendation.base-url:}")
    private String recommendationBaseUrl;
    @Value("${ai.capabilities.risk.base-url:}")
    private String riskBaseUrl;

    public AICapabilityServiceImpl(ObjectMapper objectMapper,
                                   ForecastingCommandService forecastingCommandService,
                                   ForecastingQueryService forecastingQueryService) {
        this.objectMapper = objectMapper;
        this.forecastingCommandService = forecastingCommandService;
        this.forecastingQueryService = forecastingQueryService;
        this.restClient = RestClient.builder()
                .defaultHeader("Content-Type", MediaType.APPLICATION_JSON_VALUE)
                .build();
    }

    @Override
    public AICapabilityResponse invoke(AICapabilityRequest request) {
        String capability = request.getCapability();
        String payload = request.getPayload();
        if (isInternalForecastingCapability(capability)) {
            return invokeForecasting(capability, payload);
        }
        String endpoint = resolveEndpoint(capability);

        if (endpoint == null) {
            String error = "Unsupported AI capability: " + capability;
            log.warn(error);
            return AICapabilityResponse.newBuilder()
                    .setSuccess(false).setError(error).build();
        }

        try {
            String body = restClient.post()
                    .uri(endpoint)
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(payload)
                    .retrieve()
                    .body(String.class);
            if (body == null) {
                body = "";
            }
            return AICapabilityResponse.newBuilder()
                    .setSuccess(true)
                    .setData(body)
                    .build();
        } catch (Exception e) {
            log.error("AI capability {} invocation failed: {}", capability, e.getMessage());
            return AICapabilityResponse.newBuilder()
                    .setSuccess(false)
                    .setError(e.getMessage() == null ? e.toString() : e.getMessage())
                    .build();
        }
    }

    @Override
    public CompletableFuture<AICapabilityResponse> invokeAsync(AICapabilityRequest request) {
        return CompletableFuture.completedFuture(invoke(request));
    }

    private boolean isInternalForecastingCapability(String capability) {
        return "DEMAND_FORECASTING".equals(capability)
                || "DEMAND_FORECASTING_HISTORY".equals(capability)
                || "DEMAND_FORECASTING_WAREHOUSE".equals(capability);
    }

    private AICapabilityResponse invokeForecasting(String capability, String payload) {
        try {
            JsonNode input = objectMapper.readTree(payload);
            Object result = switch (capability) {
                case "DEMAND_FORECASTING" -> createForecast(input);
                case "DEMAND_FORECASTING_HISTORY" -> forecastListResult(forecastingQueryService.getForecastHistory(
                        requiredText(input, "skuCode"),
                        LocalDate.parse(requiredText(input, "startDate")),
                        LocalDate.parse(requiredText(input, "endDate"))));
                case "DEMAND_FORECASTING_WAREHOUSE" -> forecastListResult(forecastingQueryService.getForecastByWarehouse(
                        requiredLong(input, "warehouseId")));
                default -> throw new IllegalArgumentException("Unsupported internal forecasting capability: " + capability);
            };
            return AICapabilityResponse.newBuilder()
                    .setSuccess(true)
                    .setData(objectMapper.writeValueAsString(result))
                    .build();
        } catch (Exception e) {
            log.error("Internal forecasting capability {} failed: {}", capability, e.getMessage(), e);
            return AICapabilityResponse.newBuilder()
                    .setSuccess(false)
                    .setError(e.getMessage() == null ? e.toString() : e.getMessage())
                    .build();
        }
    }

    private Map<String, Object> forecastListResult(List<SalesForecast> forecasts) {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("forecasts", forecasts);
        result.put("count", forecasts.size());
        return result;
    }

    private Map<String, Object> createForecast(JsonNode input) {
        String skuCode = requiredText(input, "skuCode");
        String skuName = input.path("skuName").asText(skuCode);
        Long warehouseId = requiredLong(input, "warehouseId");
        LocalDate forecastDate = LocalDate.parse(requiredText(input, "forecastDate"));
        String algorithm = input.path("algorithm").asText("SMA");
        int windowSize = input.path("windowSize").asInt(7);
        Long forecastId = forecastingCommandService.createForecastWithAlgorithm(
                skuCode, skuName, warehouseId, forecastDate, algorithm, windowSize);
        SalesForecast forecast = forecastingQueryService.getForecastById(forecastId)
                .orElseThrow(() -> new IllegalStateException("Created forecast could not be reloaded: " + forecastId));
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("forecastId", forecast.getId());
        result.put("skuCode", forecast.getSkuCode());
        result.put("predictedQuantity", forecast.getForecastQuantity());
        result.put("confidence", forecast.getConfidenceLevel());
        result.put("modelName", forecast.getForecastModel());
        result.put("forecastDate", forecast.getForecastDate());
        result.put("warehouseId", forecast.getWarehouseId());
        return result;
    }

    private String requiredText(JsonNode input, String field) {
        String value = input.path(field).asText(null);
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException("Missing required forecasting field: " + field);
        }
        return value;
    }

    private Long requiredLong(JsonNode input, String field) {
        JsonNode value = input.path(field);
        if (!value.canConvertToLong()) {
            throw new IllegalArgumentException("Invalid required forecasting field: " + field);
        }
        return value.longValue();
    }

    /**
     * Resolve configured external AI endpoints. Internal forecasting operations
     * are handled directly by the application services above.
     */
    private String resolveEndpoint(String capability) {
        if (capability == null) {
            return null;
        }
        return switch (capability) {
            case "FORECASTING" -> url(forecastingBaseUrl, "/api/v1/forecast");
            // anomaly detection (factory AnomalyDetectionClient + warehouse)
            case "ANOMALY_DETECTION" -> url(anomalyBaseUrl, "/api/anomaly/detect");
            case "SENSOR_ANOMALY_DETECTION" -> url(anomalyBaseUrl, "/api/anomaly/detect/sensor");
            case "INVENTORY_ANOMALY_DETECTION" -> url(anomalyBaseUrl, "/api/anomaly/detect/inventory");
            case "ACTIVE_ANOMALY_ALERTS" -> url(anomalyBaseUrl, "/api/anomaly/alerts/active");
            case "ANOMALY_PREDICTION" -> url(anomalyBaseUrl, "/api/anomaly/predict");
            case "RISK_SCORING" -> url(riskBaseUrl, "/api/v1/score");
            // location / recommendation (factory LocationRecommendationClient + warehouse)
            case "LOCATION_RECOMMENDATION" -> url(locationBaseUrl, "/api/recommendation/location");
            case "LOCATION_BATCH_RECOMMENDATION" -> url(locationBaseUrl, "/api/recommendation/location/batch");
            case "PRODUCT_CORRELATION" -> url(locationBaseUrl, "/api/recommendation/correlation");
            case "TURNOVER_ANALYSIS" -> url(locationBaseUrl, "/api/recommendation/turnover");
            case "RECOMMENDATION" -> url(recommendationBaseUrl, "/api/v1/recommend");
            default -> fallbackEndpoint(capability);
        };
    }

    /**
     * Warehouse capabilities use generic capability ids; map them to the same
     * external runtimes. Unknown ids are rejected rather than silently routed.
     */
    private String fallbackEndpoint(String capability) {
        return switch (capability) {
            case "demand-forecasting", "ai-forecasting" -> url(forecastingBaseUrl, "/api/v1/forecast");
            case "location-recommendation", "ai-location" -> url(locationBaseUrl, "/api/v1/recommend");
            case "restock-suggestion", "ai-restock" -> url(recommendationBaseUrl, "/api/v1/recommend");
            case "anomaly-detection", "ai-anomaly" -> url(anomalyBaseUrl, "/api/v1/score");
            default -> null;
        };
    }

    private String url(String baseUrl, String path) {
        if (baseUrl == null || baseUrl.isBlank()) {
            return null;
        }
        String base = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
        return base + path;
    }
}
