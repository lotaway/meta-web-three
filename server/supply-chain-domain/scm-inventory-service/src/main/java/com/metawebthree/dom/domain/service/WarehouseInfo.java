package com.metawebthree.dom.domain.service;

public class WarehouseInfo {
    private Long id;
    private String name;
    private String region;
    private Double latitude;
    private Double longitude;

    public WarehouseInfo() {}

    public WarehouseInfo(Long id, String name, String region, Double latitude, Double longitude) {
        this.id = id;
        this.name = name;
        this.region = region;
        this.latitude = latitude;
        this.longitude = longitude;
    }

    public Long getId() { return id; }
    public void setId(Long id) { this.id = id; }
    public String getName() { return name; }
    public void setName(String name) { this.name = name; }
    public String getRegion() { return region; }
    public void setRegion(String region) { this.region = region; }
    public Double getLatitude() { return latitude; }
    public void setLatitude(Double latitude) { this.latitude = latitude; }
    public Double getLongitude() { return longitude; }
    public void setLongitude(Double longitude) { this.longitude = longitude; }
}
