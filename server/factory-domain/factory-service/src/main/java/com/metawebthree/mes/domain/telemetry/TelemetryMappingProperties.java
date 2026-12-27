package com.metawebthree.mes.domain.telemetry;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Plain value object for telemetry field mapping. Bound to configuration by
 * {@code TelemetrySourceConfig}, which owns the Spring {@code @ConfigurationProperties}
 * annotation so the domain package stays framework-free.
 */
public class TelemetryMappingProperties {

    private String sourceName = "FIELD";
    private String timestampField = "timestamp";
    private String eventIdField = "eventId";
    private String qualityField = "quality";
    private String unitField = "unit";
    private String deviceCodeSegment = "device";
    private String unsEnterprise = "enterprise";
    private String unsSite = "site";
    private String unsArea = "area";
    private String unsLine = "line";
    private String unsCell = "cell";
    private String unsDevice = "device";
    private String unsTag = "tag";
    private List<String> topicPatterns = new ArrayList<>();
    private Map<String, String> qualityValues = new LinkedHashMap<>();
    private Map<String, String> pointAliases = new LinkedHashMap<>();
    private Simulated simulated = new Simulated();
    private Retry retry = new Retry();

    public TelemetryMappingProperties() {
        topicPatterns.add("mes/equipment/+/telemetry");
        qualityValues.put("good", TelemetryPoint.QUALITY_GOOD);
        qualityValues.put("ok", TelemetryPoint.QUALITY_GOOD);
        qualityValues.put("bad", TelemetryPoint.QUALITY_BAD);
        qualityValues.put("error", TelemetryPoint.QUALITY_BAD);
    }

    public String getSourceName() { return sourceName; }
    public void setSourceName(String sourceName) { this.sourceName = sourceName; }
    public String getTimestampField() { return timestampField; }
    public void setTimestampField(String timestampField) { this.timestampField = timestampField; }
    public String getEventIdField() { return eventIdField; }
    public void setEventIdField(String eventIdField) { this.eventIdField = eventIdField; }
    public String getQualityField() { return qualityField; }
    public void setQualityField(String qualityField) { this.qualityField = qualityField; }
    public String getUnitField() { return unitField; }
    public void setUnitField(String unitField) { this.unitField = unitField; }
    public String getDeviceCodeSegment() { return deviceCodeSegment; }
    public void setDeviceCodeSegment(String deviceCodeSegment) { this.deviceCodeSegment = deviceCodeSegment; }
    public String getUnsEnterprise() { return unsEnterprise; }
    public void setUnsEnterprise(String unsEnterprise) { this.unsEnterprise = unsEnterprise; }
    public String getUnsSite() { return unsSite; }
    public void setUnsSite(String unsSite) { this.unsSite = unsSite; }
    public String getUnsArea() { return unsArea; }
    public void setUnsArea(String unsArea) { this.unsArea = unsArea; }
    public String getUnsLine() { return unsLine; }
    public void setUnsLine(String unsLine) { this.unsLine = unsLine; }
    public String getUnsCell() { return unsCell; }
    public void setUnsCell(String unsCell) { this.unsCell = unsCell; }
    public String getUnsDevice() { return unsDevice; }
    public void setUnsDevice(String unsDevice) { this.unsDevice = unsDevice; }
    public String getUnsTag() { return unsTag; }
    public void setUnsTag(String unsTag) { this.unsTag = unsTag; }
    public List<String> getTopicPatterns() { return topicPatterns; }
    public void setTopicPatterns(List<String> topicPatterns) { this.topicPatterns = topicPatterns; }
    public Map<String, String> getQualityValues() { return qualityValues; }
    public void setQualityValues(Map<String, String> qualityValues) { this.qualityValues = qualityValues; }
    public Map<String, String> getPointAliases() { return pointAliases; }
    public void setPointAliases(Map<String, String> pointAliases) { this.pointAliases = pointAliases; }
    public Simulated getSimulated() { return simulated; }
    public void setSimulated(Simulated simulated) { this.simulated = simulated; }
    public Retry getRetry() { return retry; }
    public void setRetry(Retry retry) { this.retry = retry; }

    public static class Retry {
        private int maxAttempts = 3;
        private long initialDelayMs = 250;
        private long maxDelayMs = 2000;

        public int getMaxAttempts() { return maxAttempts; }
        public void setMaxAttempts(int maxAttempts) { this.maxAttempts = maxAttempts; }
        public long getInitialDelayMs() { return initialDelayMs; }
        public void setInitialDelayMs(long initialDelayMs) { this.initialDelayMs = initialDelayMs; }
        public long getMaxDelayMs() { return maxDelayMs; }
        public void setMaxDelayMs(long maxDelayMs) { this.maxDelayMs = maxDelayMs; }
    }

    public static class Simulated {
        private boolean enabled = false;
        private String deviceCode = "SIM-PLC-001";
        private List<String> tags = new ArrayList<>(List.of("temperature", "vibration", "pressure"));
        private long intervalMs = 5000;

        public boolean isEnabled() { return enabled; }
        public void setEnabled(boolean enabled) { this.enabled = enabled; }
        public String getDeviceCode() { return deviceCode; }
        public void setDeviceCode(String deviceCode) { this.deviceCode = deviceCode; }
        public List<String> getTags() { return tags; }
        public void setTags(List<String> tags) { this.tags = tags; }
        public long getIntervalMs() { return intervalMs; }
        public void setIntervalMs(long intervalMs) { this.intervalMs = intervalMs; }
    }
}
