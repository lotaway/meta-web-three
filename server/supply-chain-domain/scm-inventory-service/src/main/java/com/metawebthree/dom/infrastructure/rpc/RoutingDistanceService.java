package com.metawebthree.dom.infrastructure.rpc;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.util.UriComponentsBuilder;
import lombok.extern.slf4j.Slf4j;

import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

@Component
@Slf4j
public class RoutingDistanceService {

    private final RestTemplate restTemplate;
    private final ObjectMapper objectMapper;
    private final String geocodingUrl;
    private final String routingUrl;
    private final String userAgent;
    private final Map<String, Coordinates> geocodingCache = new ConcurrentHashMap<>();

    public RoutingDistanceService(
            RestTemplate restTemplate,
            ObjectMapper objectMapper,
            @Value("${dom.routing.geocoding-url:https://nominatim.openstreetmap.org/search}") String geocodingUrl,
            @Value("${dom.routing.routing-url:https://router.project-osrm.org/route/v1/driving}") String routingUrl,
            @Value("${dom.routing.user-agent:meta-web-three}") String userAgent) {
        this.restTemplate = restTemplate;
        this.objectMapper = objectMapper;
        this.geocodingUrl = geocodingUrl;
        this.routingUrl = routingUrl;
        this.userAgent = userAgent;
    }

    public Double distanceKm(String origin, String destinationAddress, Double destinationLatitude, Double destinationLongitude) {
        return distanceKm(origin, null, null, destinationAddress, destinationLatitude, destinationLongitude);
    }

    public Double distanceKm(
            String originAddress,
            Double originLatitude,
            Double originLongitude,
            String destinationAddress,
            Double destinationLatitude,
            Double destinationLongitude) {
        Coordinates source = validCoordinates(originLatitude, originLongitude)
                ? new Coordinates(originLatitude, originLongitude)
                : geocode(originAddress);
        Coordinates destination = validCoordinates(destinationLatitude, destinationLongitude)
                ? new Coordinates(destinationLatitude, destinationLongitude)
                : geocode(destinationAddress);
        if (source == null || destination == null) return null;
        if (source == null) return null;
        String path = String.format(Locale.ROOT, "/%.7f,%.7f;%.7f,%.7f",
                source.longitude(), source.latitude(), destination.longitude(), destination.latitude());
        String url = UriComponentsBuilder.fromUriString(routingUrl + path)
                .queryParam("overview", "false")
                .queryParam("alternatives", "false")
                .queryParam("steps", "false")
                .build()
                .toUriString();
        JsonNode response = getJson(url);
        JsonNode routes = response == null ? null : response.path("routes");
        if (routes == null || !routes.isArray() || routes.isEmpty()) return null;
        double meters = routes.get(0).path("distance").asDouble(Double.NaN);
        return Double.isFinite(meters) && meters >= 0 ? meters / 1000.0 : null;
    }

    private Coordinates geocode(String address) {
        if (address == null || address.isBlank()) return null;
        String key = address.trim().toLowerCase(Locale.ROOT);
        return geocodingCache.computeIfAbsent(key, ignored -> requestCoordinates(address));
    }

    private Coordinates requestCoordinates(String address) {
        String url = UriComponentsBuilder.fromUriString(geocodingUrl)
                .queryParam("q", address)
                .queryParam("format", "jsonv2")
                .queryParam("limit", 1)
                .build()
                .encode()
                .toUriString();
        JsonNode response = getJson(url);
        if (response == null || !response.isArray() || response.isEmpty()) return null;
        JsonNode result = response.get(0);
        double latitude = result.path("lat").asDouble(Double.NaN);
        double longitude = result.path("lon").asDouble(Double.NaN);
        return validCoordinates(latitude, longitude) ? new Coordinates(latitude, longitude) : null;
    }

    private JsonNode getJson(String url) {
        HttpHeaders headers = new HttpHeaders();
        headers.setAccept(java.util.List.of(MediaType.APPLICATION_JSON));
        headers.set(HttpHeaders.USER_AGENT, userAgent);
        try {
            String body = restTemplate.exchange(url, HttpMethod.GET, new HttpEntity<>(headers), String.class)
                    .getBody();
            return body == null ? null : objectMapper.readTree(body);
        } catch (Exception exception) {
            log.warn("Routing provider request failed: {}", exception.getMessage());
            return null;
        }
    }

    private boolean validCoordinates(Double latitude, Double longitude) {
        return latitude != null && longitude != null
                && Double.isFinite(latitude) && Double.isFinite(longitude)
                && latitude >= -90 && latitude <= 90
                && longitude >= -180 && longitude <= 180;
    }

    private record Coordinates(double latitude, double longitude) {
    }
}
