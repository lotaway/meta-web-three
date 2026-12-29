package com.metawebthree.mes.domain.entity;

import java.math.BigDecimal;
import java.math.MathContext;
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
        private BigDecimal requiredQuantity;
        private BigDecimal issuedQuantity;
        private BigDecimal pendingQuantity;
        private BigDecimal scrapQuantity;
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
                          BigDecimal requiredQuantity, String unitCode, String unitName) {
            if (materialCode == null || materialCode.isBlank()) throw new IllegalArgumentException("Material code is required");
            if (requiredQuantity == null || requiredQuantity.signum() <= 0) throw new IllegalArgumentException("Required material quantity must be positive");
            if (unitCode == null || unitCode.isBlank()) throw new IllegalArgumentException("Material unit code is required");
            this.requirementId = requirementId;
            this.materialCode = materialCode;
            this.materialName = materialName;
            this.requiredQuantity = requiredQuantity;
            this.unitCode = unitCode;
            this.unitName = unitName;
            this.issuedQuantity = BigDecimal.ZERO;
            this.pendingQuantity = requiredQuantity;
            this.scrapQuantity = BigDecimal.ZERO;
            this.status = ItemStatus.PENDING.name();
            this.createdAt = LocalDateTime.now();
            this.updatedAt = LocalDateTime.now();
        }

        public void issue(BigDecimal quantity) {
            requirePositiveQuantity(quantity, "Issue quantity must be positive");
            if (pendingQuantity == null || quantity.compareTo(pendingQuantity) > 0) throw new IllegalArgumentException("Issue quantity exceeds pending quantity");
            issuedQuantity = issuedQuantity.add(quantity);
            pendingQuantity = pendingQuantity.subtract(quantity);
            status = pendingQuantity.signum() == 0 ? ItemStatus.ISSUED.name() : ItemStatus.PARTIALLY_ISSUED.name();
            updatedAt = LocalDateTime.now();
        }

        public void recordScrap(BigDecimal quantity) {
            requirePositiveQuantity(quantity, "Scrap quantity must be positive");
            if (scrapQuantity.add(quantity).compareTo(issuedQuantity) > 0) throw new IllegalArgumentException("Scrap quantity cannot exceed issued quantity");
            scrapQuantity = scrapQuantity.add(quantity);
            updatedAt = LocalDateTime.now();
        }

        public void cancelIssue(BigDecimal quantity) {
            requirePositiveQuantity(quantity, "Cancel quantity must be positive");
            if (quantity.compareTo(issuedQuantity) > 0) throw new IllegalArgumentException("Cancel quantity exceeds issued quantity");
            if (issuedQuantity.subtract(quantity).compareTo(scrapQuantity) < 0) throw new IllegalArgumentException("Cannot reverse issued quantity already recorded as scrap");
            issuedQuantity = issuedQuantity.subtract(quantity);
            pendingQuantity = pendingQuantity.add(quantity);
            status = issuedQuantity.signum() == 0 ? ItemStatus.PENDING.name() : ItemStatus.PARTIALLY_ISSUED.name();
            updatedAt = LocalDateTime.now();
        }

        private void requirePositiveQuantity(BigDecimal quantity, String message) {
            if (quantity == null || quantity.signum() <= 0) throw new IllegalArgumentException(message);
        }

        public void complete() {
            this.status = ItemStatus.ISSUED.name();
            this.pendingQuantity = BigDecimal.ZERO;
            this.updatedAt = LocalDateTime.now();
        }
        
        public Double getIssueCompletionRate() {
        if (items.isEmpty()) return 0.0;
        BigDecimal totalIssued = items.stream()
                .map(MaterialRequirementItem::getIssuedQuantity)
                .reduce(BigDecimal.ZERO, BigDecimal::add);
        BigDecimal totalRequired = items.stream()
                .map(MaterialRequirementItem::getRequiredQuantity)
                .reduce(BigDecimal.ZERO, BigDecimal::add);
        if (totalRequired.signum() == 0) return 0.0;
        return totalIssued.multiply(BigDecimal.valueOf(100))
                .divide(totalRequired, MathContext.DECIMAL64)
                .doubleValue();
    }

    public Map<String, BigDecimal> getPendingSummary() {
        Map<String, BigDecimal> summary = new HashMap<>();
        for (MaterialRequirementItem item : items) {
            summary.put(item.getMaterialCode(), item.getPendingQuantity());
        }
        return summary;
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
        public BigDecimal getRequiredQuantity() { return requiredQuantity; }
        public void setRequiredQuantity(BigDecimal requiredQuantity) { this.requiredQuantity = requiredQuantity; }
        public BigDecimal getIssuedQuantity() { return issuedQuantity; }
        public void setIssuedQuantity(BigDecimal issuedQuantity) { this.issuedQuantity = issuedQuantity; }
        public BigDecimal getPendingQuantity() { return pendingQuantity; }
        public void setPendingQuantity(BigDecimal pendingQuantity) { this.pendingQuantity = pendingQuantity; }
        public BigDecimal getScrapQuantity() { return scrapQuantity; }
        public void setScrapQuantity(BigDecimal scrapQuantity) { this.scrapQuantity = scrapQuantity; }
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
            if (!"MATERIAL".equals(item.getItemType()) && !"COMPONENT".equals(item.getItemType())
                    || item.getParentMaterialCode() != null && !item.getParentMaterialCode().isBlank()) {
                throw new IllegalStateException("Only root-level material and component items can be calculated directly");
            }
            BigDecimal requiredQuantity = calculateRequiredQuantity(item, quantity);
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
    
    private BigDecimal calculateRequiredQuantity(BomItem item, Integer quantity) {
        Double itemQuantity = item.getQuantity();
        Double itemScrapRate = item.getScrapRate();
        if (itemQuantity == null || !Double.isFinite(itemQuantity) || itemQuantity <= 0) {
            throw new IllegalStateException("BOM item quantity must be positive and finite");
        }
        if (itemScrapRate != null
                && (!Double.isFinite(itemScrapRate) || itemScrapRate < 0 || itemScrapRate >= 1)) {
            throw new IllegalStateException("BOM item scrap rate must be between zero and one");
        }
        BigDecimal scrapRate = itemScrapRate == null ? BigDecimal.ZERO : BigDecimal.valueOf(itemScrapRate);
        return BigDecimal.valueOf(itemQuantity)
                .multiply(BigDecimal.valueOf(quantity))
                .divide(BigDecimal.ONE.subtract(scrapRate), MathContext.DECIMAL128);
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

    public void issueItem(Long itemId, BigDecimal quantity) {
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

    public void recordScrap(Long itemId, BigDecimal quantity) {
        if (!RequirementStatus.ISSUED.name().equals(status)
                && !RequirementStatus.PARTIALLY_ISSUED.name().equals(status)) {
            throw new IllegalStateException("Scrap can only be recorded against issued material requirements");
        }
        findItem(itemId).recordScrap(quantity);
        updatedAt = LocalDateTime.now();
    }

    public void cancelIssueItem(Long itemId, BigDecimal quantity) {
        if (!RequirementStatus.ISSUED.name().equals(status)
                && !RequirementStatus.PARTIALLY_ISSUED.name().equals(status)) {
            throw new IllegalStateException("Only issued material requirements can reverse issued quantities");
        }
        MaterialRequirementItem item = findItem(itemId);
        item.cancelIssue(quantity);
        boolean hasIssuedQuantity = items.stream()
                .map(MaterialRequirementItem::getIssuedQuantity)
                .anyMatch(issued -> issued != null && issued.signum() > 0);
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
                .anyMatch(quantity -> quantity != null && quantity.signum() > 0);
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
        if (items.isEmpty()) return 0.0;
        BigDecimal totalIssued = items.stream()
                .map(MaterialRequirementItem::getIssuedQuantity)
                .reduce(BigDecimal.ZERO, BigDecimal::add);
        BigDecimal totalRequired = items.stream()
                .map(MaterialRequirementItem::getRequiredQuantity)
                .reduce(BigDecimal.ZERO, BigDecimal::add);
        if (totalRequired.signum() == 0) return 0.0;
        return totalIssued.multiply(BigDecimal.valueOf(100))
                .divide(totalRequired, MathContext.DECIMAL64)
                .doubleValue();
    }

    public Map<String, BigDecimal> getPendingSummary() {
        Map<String, BigDecimal> summary = new HashMap<>();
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