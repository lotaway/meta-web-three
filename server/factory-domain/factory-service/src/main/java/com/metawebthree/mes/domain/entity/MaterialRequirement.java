package com.metawebthree.mes.domain.entity;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

public class MaterialRequirement {
    
    private Long id;
    private String requirementNo;
    private String workOrderNo;
    private String productCode;
    private String productName;
    private Integer quantity;
    private String bomVersion;
    private Long bomId;
    private LocalDateTime bomEffectiveAt;
    private String status;
    private String warehouseId;
    private String workshopId;
    private String requirementType;
    private LocalDateTime requiredDate;
    private String createdBy;
    private String updatedBy;
    private LocalDateTime createdAt;
    private LocalDateTime updatedAt;
    
    private List<MaterialRequirementItem> items = new ArrayList<>();
    
    public enum RequirementStatus {
        DRAFT,
        CONFIRMED,
        ISSUED,
        PARTIALLY_ISSUED,
        COMPLETED,
        CANCELLED
    }
    
    public enum RequirementType {
        NORMAL,
        EMERGENCY,
        REWORK
    }
    
    public static class MaterialRequirementItem {
        private Long id;
        private Long requirementId;
        private String materialCode;
        private String materialName;
        private String materialSpec;
        private String unitCode;
        private String unitName;
        private Double requiredQuantity;
        private Double issuedQuantity;
        private Double pendingQuantity;
        private Double scrapQuantity;
        private String locationId;
        private String batchNo;
        private String status;
        private String remark;
        private LocalDateTime requiredDate;
        private LocalDateTime createdAt;
        private LocalDateTime updatedAt;
        
        public enum ItemStatus {
            PENDING,
            ISSUED,
            PARTIALLY_ISSUED
        }
        
        public void create(Long requirementId, String materialCode, String materialName,
                          Double requiredQuantity, String unitCode, String unitName) {
            if (materialCode == null || materialCode.isBlank()) {
                throw new IllegalArgumentException("Material code is required");
            }
            if (requiredQuantity == null || !Double.isFinite(requiredQuantity) || requiredQuantity <= 0) {
                throw new IllegalArgumentException("Required material quantity must be a positive finite number");
            }
            if (unitCode == null || unitCode.isBlank()) {
                throw new IllegalArgumentException("Material unit code is required");
            }
            this.requirementId = requirementId;
            this.materialCode = materialCode;
            this.materialName = materialName;
            this.requiredQuantity = requiredQuantity;
            this.unitCode = unitCode;
            this.unitName = unitName;
            this.issuedQuantity = 0.0;
            this.pendingQuantity = requiredQuantity;
            this.scrapQuantity = 0.0;
            this.status = ItemStatus.PENDING.name();
            this.createdAt = LocalDateTime.now();
            this.updatedAt = LocalDateTime.now();
        }
        
        public void issue(Double quantity) {
            if (quantity == null || !Double.isFinite(quantity) || quantity <= 0) {
                throw new IllegalArgumentException("Issue quantity must be a positive finite number");
            }
            if (pendingQuantity == null || !Double.isFinite(pendingQuantity) || quantity > pendingQuantity) {
                throw new IllegalArgumentException("Issue quantity exceeds pending quantity");
            }
            this.issuedQuantity = (issuedQuantity == null ? 0 : issuedQuantity) + quantity;
            this.pendingQuantity -= quantity;
            this.status = pendingQuantity <= 0
                    ? ItemStatus.ISSUED.name()
                    : ItemStatus.PARTIALLY_ISSUED.name();
            this.updatedAt = LocalDateTime.now();
        }
        
        public void recordScrap(Double quantity) {
            if (quantity == null || !Double.isFinite(quantity) || quantity <= 0) {
                throw new IllegalArgumentException("Scrap quantity must be a positive finite number");
            }
            double issued = issuedQuantity == null ? 0 : issuedQuantity;
            double scrap = scrapQuantity == null ? 0 : scrapQuantity;
            if (scrap + quantity > issued) {
                throw new IllegalArgumentException("Scrap quantity cannot exceed issued quantity");
            }
            scrapQuantity = scrap + quantity;
            updatedAt = LocalDateTime.now();
        }

        public void cancelIssue(Double quantity) {
            if (quantity == null || !Double.isFinite(quantity) || quantity <= 0) {
                throw new IllegalArgumentException("Cancel quantity must be a positive finite number");
            }
            if (issuedQuantity == null || quantity > issuedQuantity) {
                throw new IllegalArgumentException("Cancel quantity exceeds issued quantity");
            }
            if (issuedQuantity - quantity < (scrapQuantity == null ? 0 : scrapQuantity)) {
                throw new IllegalArgumentException("Cannot reverse issued quantity already recorded as scrap");
            }
            this.issuedQuantity -= quantity;
            this.pendingQuantity = (pendingQuantity == null ? 0 : pendingQuantity) + quantity;
            this.status = issuedQuantity <= 0
                    ? ItemStatus.PENDING.name()
                    : ItemStatus.PARTIALLY_ISSUED.name();
            this.updatedAt = LocalDateTime.now();
        }
        
        public void complete() {
            this.status = ItemStatus.ISSUED.name();
            this.pendingQuantity = 0.0;
            this.updatedAt = LocalDateTime.now();
        }
        
        public Double getIssueCompletionRate() {
            if (requiredQuantity == null || requiredQuantity == 0) {
                return 0.0;
            }
            return (issuedQuantity / requiredQuantity) * 100;
        }
        
        // Getters and Setters
        public Long getId() { return id; }
        public void setId(Long id) { this.id = id; }
        public Long getRequirementId() { return requirementId; }
        public void setRequirementId(Long requirementId) { this.requirementId = requirementId; }
        public String getMaterialCode() { return materialCode; }
        public void setMaterialCode(String materialCode) { this.materialCode = materialCode; }
        public String getMaterialName() { return materialName; }
        public void setMaterialName(String materialName) { this.materialName = materialName; }
        public String getMaterialSpec() { return materialSpec; }
        public void setMaterialSpec(String materialSpec) { this.materialSpec = materialSpec; }
        public String getUnitCode() { return unitCode; }
        public void setUnitCode(String unitCode) { this.unitCode = unitCode; }
        public String getUnitName() { return unitName; }
        public void setUnitName(String unitName) { this.unitName = unitName; }
        public Double getRequiredQuantity() { return requiredQuantity; }
        public void setRequiredQuantity(Double requiredQuantity) { this.requiredQuantity = requiredQuantity; }
        public Double getIssuedQuantity() { return issuedQuantity; }
        public void setIssuedQuantity(Double issuedQuantity) { this.issuedQuantity = issuedQuantity; }
        public Double getPendingQuantity() { return pendingQuantity; }
        public void setPendingQuantity(Double pendingQuantity) { this.pendingQuantity = pendingQuantity; }
        public Double getScrapQuantity() { return scrapQuantity; }
        public void setScrapQuantity(Double scrapQuantity) { this.scrapQuantity = scrapQuantity; }
        public String getLocationId() { return locationId; }
        public void setLocationId(String locationId) { this.locationId = locationId; }
        public String getBatchNo() { return batchNo; }
        public void setBatchNo(String batchNo) { this.batchNo = batchNo; }
        public String getStatus() { return status; }
        public void setStatus(String status) { this.status = status; }
        public String getRemark() { return remark; }
        public void setRemark(String remark) { this.remark = remark; }
        public LocalDateTime getRequiredDate() { return requiredDate; }
        public void setRequiredDate(LocalDateTime requiredDate) { this.requiredDate = requiredDate; }
        public LocalDateTime getCreatedAt() { return createdAt; }
        public void setCreatedAt(LocalDateTime createdAt) { this.createdAt = createdAt; }
        public LocalDateTime getUpdatedAt() { return updatedAt; }
        public void setUpdatedAt(LocalDateTime updatedAt) { this.updatedAt = updatedAt; }
    }
    
    public void create(String requirementNo, String workOrderNo, String productCode,
                      String productName, Integer quantity) {
        this.requirementNo = requirementNo;
        this.workOrderNo = workOrderNo;
        this.productCode = productCode;
        this.productName = productName;
        this.quantity = quantity;
        this.status = RequirementStatus.DRAFT.name();
        this.requirementType = RequirementType.NORMAL.name();
        this.createdAt = LocalDateTime.now();
        this.updatedAt = LocalDateTime.now();
    }
    
    public void addItem(MaterialRequirementItem item) {
        // 检查物料是否重复
        boolean exists = items.stream()
                .anyMatch(i -> i.getMaterialCode().equals(item.getMaterialCode()));
        if (exists) {
            throw new IllegalArgumentException("Material already exists: " + item.getMaterialCode());
        }
        this.items.add(item);
        this.updatedAt = LocalDateTime.now();
    }
    
    public void calculateFromBom(BomBillOfMaterials bom, Integer quantity) {
        calculateFromBom(bom, quantity, bom == null ? null : bom.getEffectiveDate());
    }

    public void calculateFromBom(
            BomBillOfMaterials bom, Integer quantity, LocalDateTime effectiveAt) {
        if (bom == null || bom.getItems() == null) {
            throw new IllegalArgumentException("BOM is invalid");
        }
        if (quantity == null || quantity <= 0) {
            throw new IllegalArgumentException("Product quantity must be positive");
        }
        List<BomItem> activeItems = bom.getActiveItems();
        if (activeItems.isEmpty()) {
            throw new IllegalStateException("BOM has no active material items");
        }
        List<MaterialRequirementItem> calculatedItems = new ArrayList<>(activeItems.size());
        Set<String> materialCodes = new HashSet<>();
        for (BomItem item : activeItems) {
            if (item == null || item.getMaterialCode() == null || !materialCodes.add(item.getMaterialCode())) {
                throw new IllegalStateException("BOM contains an invalid or duplicate material code");
            }
            if ("SUBASSEMBLY".equals(item.getItemType())
                    || item.getParentMaterialCode() != null && !item.getParentMaterialCode().isBlank()) {
                throw new IllegalStateException("Hierarchical BOM must be expanded by the BY_BOM split service");
            }
            Double requiredQuantity = item.calculateMaterialDemand(quantity);
            MaterialRequirementItem requirementItem = new MaterialRequirementItem();
            requirementItem.create(
                    this.id,
                    item.getMaterialCode(),
                    item.getMaterialName(),
                    requiredQuantity,
                    item.getUnitCode(),
                    item.getUnitName());
            requirementItem.setMaterialSpec(item.getMaterialSpec());
            calculatedItems.add(requirementItem);
        }
        this.productCode = bom.getProductCode();
        this.productName = bom.getProductName();
        this.quantity = quantity;
        this.bomId = bom.getId();
        this.bomVersion = bom.getVersion();
        this.bomEffectiveAt = effectiveAt;
        this.items = calculatedItems;
        this.updatedAt = LocalDateTime.now();
    }
    
    public void confirm() {
        if (!RequirementStatus.DRAFT.name().equals(this.status)) {
            throw new IllegalStateException("Only draft material requirements can be confirmed");
        }
        if (items.isEmpty()) {
            throw new IllegalStateException("Material requirement must contain at least one item");
        }
        this.status = RequirementStatus.CONFIRMED.name();
        this.updatedAt = LocalDateTime.now();
    }

    public void issueItem(Long itemId, Double quantity) {
        if (!RequirementStatus.CONFIRMED.name().equals(status)
                && !RequirementStatus.PARTIALLY_ISSUED.name().equals(status)) {
            throw new IllegalStateException("Only confirmed material requirements can be issued");
        }
        MaterialRequirementItem item = findItem(itemId);
        item.issue(quantity);
        status = isFullyIssued()
                ? RequirementStatus.ISSUED.name()
                : RequirementStatus.PARTIALLY_ISSUED.name();
        updatedAt = LocalDateTime.now();
    }

    public void recordScrap(Long itemId, Double quantity) {
        if (!RequirementStatus.ISSUED.name().equals(status)
                && !RequirementStatus.PARTIALLY_ISSUED.name().equals(status)) {
            throw new IllegalStateException("Scrap can only be recorded against issued material requirements");
        }
        findItem(itemId).recordScrap(quantity);
        updatedAt = LocalDateTime.now();
    }

    public void cancelIssueItem(Long itemId, Double quantity) {
        if (!RequirementStatus.ISSUED.name().equals(status)
                && !RequirementStatus.PARTIALLY_ISSUED.name().equals(status)) {
            throw new IllegalStateException("Only issued material requirements can reverse issued quantities");
        }
        MaterialRequirementItem item = findItem(itemId);
        item.cancelIssue(quantity);
        boolean hasIssuedQuantity = items.stream()
                .map(MaterialRequirementItem::getIssuedQuantity)
                .anyMatch(issued -> issued != null && issued > 0);
        status = hasIssuedQuantity
                ? RequirementStatus.PARTIALLY_ISSUED.name()
                : RequirementStatus.CONFIRMED.name();
        updatedAt = LocalDateTime.now();
    }

    private MaterialRequirementItem findItem(Long itemId) {
        if (itemId == null) throw new IllegalArgumentException("Material requirement item ID is required");
        return items.stream()
                .filter(item -> itemId.equals(item.getId()))
                .findFirst()
                .orElseThrow(() -> new IllegalArgumentException("Material requirement item not found: " + itemId));
    }

    public void cancel() {
        if (!RequirementStatus.DRAFT.name().equals(this.status)
                && !RequirementStatus.CONFIRMED.name().equals(this.status)) {
            throw new IllegalStateException("Only unissued material requirements can be cancelled");
        }
        boolean hasIssuedQuantity = items.stream()
                .map(MaterialRequirementItem::getIssuedQuantity)
                .anyMatch(quantity -> quantity != null && quantity > 0);
        if (hasIssuedQuantity) {
            throw new IllegalStateException("Material requirements with issued quantities cannot be cancelled");
        }
        this.status = RequirementStatus.CANCELLED.name();
        this.updatedAt = LocalDateTime.now();
    }
    
    public boolean isFullyIssued() {
        return !items.isEmpty() && items.stream()
                .allMatch(i -> MaterialRequirementItem.ItemStatus.ISSUED.name().equals(i.getStatus()));
    }
    
    public Double getIssueCompletionRate() {
        if (items.isEmpty()) {
            return 0.0;
        }
        double totalIssued = items.stream()
                .mapToDouble(MaterialRequirementItem::getIssuedQuantity)
                .sum();
        double totalRequired = items.stream()
                .mapToDouble(MaterialRequirementItem::getRequiredQuantity)
                .sum();
        if (totalRequired == 0) {
            return 0.0;
        }
        return (totalIssued / totalRequired) * 100;
    }
    
    public Map<String, Double> getPendingSummary() {
        Map<String, Double> summary = new HashMap<>();
        for (MaterialRequirementItem item : items) {
            summary.put(item.getMaterialCode(), item.getPendingQuantity());
        }
        return summary;
    }
    
    // Getters and Setters
    public Long getId() { return id; }
    public void setId(Long id) { this.id = id; }
    public String getRequirementNo() { return requirementNo; }
    public void setRequirementNo(String requirementNo) { this.requirementNo = requirementNo; }
    public String getWorkOrderNo() { return workOrderNo; }
    public void setWorkOrderNo(String workOrderNo) { this.workOrderNo = workOrderNo; }
    public String getProductCode() { return productCode; }
    public void setProductCode(String productCode) { this.productCode = productCode; }
    public String getProductName() { return productName; }
    public void setProductName(String productName) { this.productName = productName; }
    public Integer getQuantity() { return quantity; }
    public void setQuantity(Integer quantity) { this.quantity = quantity; }
    public String getBomVersion() { return bomVersion; }
    public void setBomVersion(String bomVersion) { this.bomVersion = bomVersion; }
    public Long getBomId() { return bomId; }
    public void setBomId(Long bomId) { this.bomId = bomId; }
    public LocalDateTime getBomEffectiveAt() { return bomEffectiveAt; }
    public void setBomEffectiveAt(LocalDateTime bomEffectiveAt) { this.bomEffectiveAt = bomEffectiveAt; }
    public String getStatus() { return status; }
    public void setStatus(String status) { this.status = status; }
    public String getWarehouseId() { return warehouseId; }
    public void setWarehouseId(String warehouseId) { this.warehouseId = warehouseId; }
    public String getWorkshopId() { return workshopId; }
    public void setWorkshopId(String workshopId) { this.workshopId = workshopId; }
    public String getRequirementType() { return requirementType; }
    public void setRequirementType(String requirementType) { this.requirementType = requirementType; }
    public LocalDateTime getRequiredDate() { return requiredDate; }
    public void setRequiredDate(LocalDateTime requiredDate) { this.requiredDate = requiredDate; }
    public String getCreatedBy() { return createdBy; }
    public void setCreatedBy(String createdBy) { this.createdBy = createdBy; }
    public String getUpdatedBy() { return updatedBy; }
    public void setUpdatedBy(String updatedBy) { this.updatedBy = updatedBy; }
    public LocalDateTime getCreatedAt() { return createdAt; }
    public LocalDateTime getUpdatedAt() { return updatedAt; }
    public List<MaterialRequirementItem> getItems() { return items; }
    public void setItems(List<MaterialRequirementItem> items) { this.items = items; }
    
    public void setCreatedAt(LocalDateTime createdAt) { this.createdAt = createdAt; }
    public void setUpdatedAt(LocalDateTime updatedAt) { this.updatedAt = updatedAt; }
}