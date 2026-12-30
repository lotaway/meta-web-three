package com.metawebthree.mes.domain.service;

import com.metawebthree.mes.domain.entity.BomBillOfMaterials;
import com.metawebthree.mes.domain.entity.BomItem;
import com.metawebthree.mes.domain.entity.MaterialRequirement;
import com.metawebthree.mes.domain.entity.ProcessRoute;
import com.metawebthree.mes.domain.entity.MaterialRequirement.MaterialRequirementItem;
import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.WorkOrderSplitRule;
import com.metawebthree.mes.domain.repository.BomRepository;
import com.metawebthree.mes.domain.repository.MaterialRequirementRepository;
import com.metawebthree.mes.domain.repository.ProcessRouteRepository;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.math.BigDecimal;
import java.math.MathContext;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.UUID;

@Service
@Transactional
public class BomWorkOrderSplitter {

    private final BomRepository bomRepository;
    private final WorkOrderRepository workOrderRepository;
    private final MaterialRequirementRepository requirementRepository;
    private final ProcessRouteRepository processRouteRepository;

    public BomWorkOrderSplitter(
            BomRepository bomRepository,
            WorkOrderRepository workOrderRepository,
            MaterialRequirementRepository requirementRepository,
            ProcessRouteRepository processRouteRepository) {
        this.bomRepository = bomRepository;
        this.workOrderRepository = workOrderRepository;
        this.requirementRepository = requirementRepository;
        this.processRouteRepository = processRouteRepository;
    }

    public List<WorkOrder> split(WorkOrder parent, WorkOrderSplitRule rule) {
        WorkOrder lockedParent = lockParent(parent);
        validateRequest(lockedParent, rule);
        BomBillOfMaterials bom = resolveBom(lockedParent, rule);
        BomContext context = createContext(lockedParent, rule, bom);
        expandOwner(lockedParent, null, context, new HashSet<>());
        cancelParent(lockedParent, rule, bom, context.effectiveAt());
        return context.children();
    }

    private WorkOrder lockParent(WorkOrder parent) {
        if (parent == null || parent.getId() == null) {
            throw new IllegalArgumentException("Persisted parent work order is required");
        }
        return workOrderRepository.findByIdForUpdate(parent.getId())
                .orElseThrow(() -> new IllegalArgumentException("Parent work order not found: " + parent.getId()));
    }

    private void validateRequest(WorkOrder parent, WorkOrderSplitRule rule) {
        WorkOrderPartition.validate(parent, rule);
        if (!"BY_BOM".equals(rule.getSplitType())) {
            throw new IllegalArgumentException("BOM split requires a BY_BOM rule");
        }
        if (!WorkOrderPartition.conditionsMatch(parent, rule)) {
            throw new IllegalStateException("Work order does not satisfy split rule conditions");
        }
        if (parent.getWorkOrderNo() == null || parent.getWorkOrderNo().isBlank()
                || parent.getProductCode() == null || parent.getProductCode().isBlank()) {
            throw new IllegalArgumentException("Parent work order number and product code are required");
        }
        if (parent.getQuantity() == null || parent.getQuantity() <= 0) {
            throw new IllegalArgumentException("Parent work order quantity must be positive");
        }
        if (!workOrderRepository.findByParentWorkOrderId(parent.getId()).isEmpty()) {
            throw new IllegalStateException("Parent work order already has child work orders");
        }
        if (requirementRepository.findByWorkOrderNo(parent.getWorkOrderNo()).isPresent()) {
            throw new IllegalStateException("Parent work order already has a material requirement");
        }
    }

    private BomBillOfMaterials resolveBom(WorkOrder parent, WorkOrderSplitRule rule) {
        Long bomId = parseBomId(rule.getBomId());
        BomBillOfMaterials bom = bomRepository.findById(bomId)
                .orElseThrow(() -> new IllegalArgumentException("BOM not found: " + bomId));
        validateBomForWorkOrder(parent, bom, resolveEffectiveAt(parent));
        return bom;
    }

    private Long parseBomId(String bomId) {
        if (bomId == null || !bomId.matches("[1-9][0-9]*")) {
            throw new IllegalArgumentException("BY_BOM requires a positive BOM ID");
        }
        try {
            return Long.valueOf(bomId);
        } catch (NumberFormatException error) {
            throw new IllegalArgumentException("BOM ID is outside the supported range", error);
        }
    }

    private LocalDateTime resolveEffectiveAt(WorkOrder parent) {
        return parent.getPlannedStartTime() == null ? LocalDateTime.now() : parent.getPlannedStartTime();
    }

    private void validateBomForWorkOrder(
            WorkOrder parent, BomBillOfMaterials bom, LocalDateTime effectiveAt) {
        if (!Objects.equals(parent.getProductCode(), bom.getProductCode())) {
            throw new IllegalArgumentException("BOM product does not match parent work order product");
        }
        List<BomBillOfMaterials> effectiveMains = bomRepository.findByProductCode(parent.getProductCode())
                .stream()
                .filter(candidate -> isEffectiveMain(candidate, effectiveAt))
                .toList();
        if (effectiveMains.size() != 1 || !Objects.equals(effectiveMains.get(0).getId(), bom.getId())) {
            throw new IllegalStateException("Work order must resolve to exactly one effective MAIN BOM");
        }
        if (bom.getVersion() == null || bom.getVersion().isBlank()) {
            throw new IllegalStateException("BOM version is required");
        }
    }

    private boolean isEffectiveMain(BomBillOfMaterials bom, LocalDateTime effectiveAt) {
        if (bom == null || !"MAIN".equals(bom.getBomType()) || !"ACTIVE".equals(bom.getStatus())
                || !"ACTIVE".equals(bom.getVersionStatus())) return false;
        if (bom.getEffectiveDate() != null && bom.getEffectiveDate().isAfter(effectiveAt)) return false;
        return bom.getExpiryDate() == null || bom.getExpiryDate().isAfter(effectiveAt);
    }

    private BomContext createContext(WorkOrder parent, WorkOrderSplitRule rule, BomBillOfMaterials bom) {
        List<BomItem> activeItems = loadActiveItems(bom);
        validateItems(activeItems);
        return new BomContext(rule, bom, resolveEffectiveAt(parent), indexItems(activeItems));
    }

    private List<BomItem> loadActiveItems(BomBillOfMaterials bom) {
        if (bom.getItems() == null) throw new IllegalStateException("BOM items are missing");
        if (bom.getItems().stream().anyMatch(Objects::isNull)) {
            throw new IllegalStateException("BOM contains a null item");
        }
        List<BomItem> active = bom.getItems().stream()
                .filter(item -> "ACTIVE".equals(item.getStatus()))
                .toList();
        if (active.isEmpty()) throw new IllegalStateException("BOM has no active items");
        return active;
    }

    private void validateItems(List<BomItem> items) {
        Map<String, BomItem> byCode = new HashMap<>();
        for (BomItem item : items) {
            validateItem(item);
            if (byCode.putIfAbsent(item.getMaterialCode(), item) != null) {
                throw new IllegalStateException("BOM contains duplicate material code: " + item.getMaterialCode());
            }
        }
        validateParents(items, byCode);
    }

    private void validateItem(BomItem item) {
        if (item.getMaterialCode() == null || item.getMaterialCode().isBlank()) {
            throw new IllegalStateException("BOM item material code is required");
        }
        if (item.getUnitCode() == null || item.getUnitCode().isBlank()) {
            throw new IllegalStateException("BOM item unit code is required: " + item.getMaterialCode());
        }
        if (item.getItemType() == null
                || !List.of("MATERIAL", "COMPONENT", "SUBASSEMBLY").contains(item.getItemType())) {
            throw new IllegalStateException("Unsupported BOM item type: " + item.getItemType());
        }
        calculateRequiredQuantity(item, 1);
    }

    private void validateParents(List<BomItem> items, Map<String, BomItem> byCode) {
        boolean hasRoot = false;
        for (BomItem item : items) {
            String parentCode = item.getParentMaterialCode();
            if (parentCode == null || parentCode.isBlank()) {
                hasRoot = true;
                continue;
            }
            BomItem parent = byCode.get(parentCode);
            if (parent == null || !"SUBASSEMBLY".equals(parent.getItemType())) {
                throw new IllegalStateException("BOM item has an invalid parent: " + item.getMaterialCode());
            }
            validateNoCycle(item, byCode);
        }
        if (!hasRoot) throw new IllegalStateException("BOM hierarchy has no root items");
    }

    private void validateNoCycle(BomItem item, Map<String, BomItem> byCode) {
        Set<String> visited = new HashSet<>();
        BomItem current = item;
        while (current.getParentMaterialCode() != null && !current.getParentMaterialCode().isBlank()) {
            if (!visited.add(current.getMaterialCode())) {
                throw new IllegalStateException("BOM hierarchy contains a cycle");
            }
            current = byCode.get(current.getParentMaterialCode());
            if (current == null) throw new IllegalStateException("BOM hierarchy contains a missing parent");
        }
        if (!visited.add(current.getMaterialCode())) {
            throw new IllegalStateException("BOM hierarchy contains a cycle");
        }
    }

    private Map<String, List<BomItem>> indexItems(List<BomItem> items) {
        Map<String, List<BomItem>> children = new HashMap<>();
        for (BomItem item : items) {
            String parentCode = item.getParentMaterialCode();
            String key = parentCode == null || parentCode.isBlank() ? "" : parentCode;
            children.computeIfAbsent(key, ignored -> new ArrayList<>()).add(item);
        }
        return children;
    }

    private void expandOwner(
            WorkOrder owner, String parentMaterialCode, BomContext context, Set<String> ancestors) {
        String key = parentMaterialCode == null ? "" : parentMaterialCode;
        List<BomItem> children = context.childrenByParent().getOrDefault(key, List.of());
        List<MaterialRequirementItem> materials = new ArrayList<>();
        for (BomItem item : children) {
            BigDecimal requiredQuantity = calculateRequiredQuantity(item, owner.getQuantity());
            if ("SUBASSEMBLY".equals(item.getItemType())) {
                createSubassembly(owner, item, requiredQuantity, context, ancestors);
            } else {
                materials.add(createRequirementItem(item, requiredQuantity));
            }
        }
        saveRequirement(owner, materials, context);
    }

    private void createSubassembly(
            WorkOrder owner, BomItem item, BigDecimal requiredQuantity,
            BomContext context, Set<String> ancestors) {
        if (ancestors.contains(item.getMaterialCode())) {
            throw new IllegalStateException("BOM hierarchy contains a cycle");
        }
        int quantity = toChildQuantity(requiredQuantity, item.getMaterialCode());
        WorkOrder child = createChild(owner, item, quantity, context);
        workOrderRepository.save(child);
        context.children().add(child);
        Set<String> nextAncestors = new HashSet<>(ancestors);
        nextAncestors.add(item.getMaterialCode());
        expandOwner(child, item.getMaterialCode(), context, nextAncestors);
    }

    private int toChildQuantity(BigDecimal quantity, String materialCode) {
        try {
            int value = quantity.intValueExact();
            if (value <= 0) throw new ArithmeticException();
            return value;
        } catch (ArithmeticException error) {
            throw new IllegalStateException("Subassembly quantity must be a positive integer: " + materialCode, error);
        }
    }

    private WorkOrder createChild(
            WorkOrder owner, BomItem item, int quantity, BomContext context) {
        int sequence = context.nextSequence();
        if (context.rule().getMaxChildOrders() != null
                && sequence > context.rule().getMaxChildOrders()) {
            throw new IllegalArgumentException("BOM child work-order count exceeds maxChildOrders");
        }
        ProcessRoute route = resolveSubassemblyRoute(item.getMaterialCode(), context.effectiveAt());
        String childWorkOrderNo = createChildWorkOrderNo(owner.getWorkOrderNo(), sequence);
        if (workOrderRepository.findByWorkOrderNo(childWorkOrderNo).isPresent()) {
            throw new IllegalStateException("Generated child work-order number already exists: " + childWorkOrderNo);
        }
        WorkOrder child = new WorkOrder();
        child.createWithType(
                childWorkOrderNo,
                item.getMaterialCode(),
                item.getMaterialName(),
                quantity,
                owner.getWorkshopId(),
                String.valueOf(route.getId()),
                owner.getTypeCode());
        child.setProcessRouteVersion(route.getVersion());
        child.setProcessStepCount(route.getSteps().size());
        copyChildMetadata(child, owner, context, sequence);
        return child;
    }

    private ProcessRoute resolveSubassemblyRoute(String productCode, LocalDateTime effectiveAt) {
        List<ProcessRoute> routes = processRouteRepository.findByProductCode(productCode).stream()
                .filter(route -> route.getStatus() == ProcessRoute.RouteStatus.ACTIVE)
                .filter(route -> route.getEffectiveDate() == null || !route.getEffectiveDate().isAfter(effectiveAt))
                .filter(route -> route.getExpiryDate() == null || route.getExpiryDate().isAfter(effectiveAt))
                .toList();
        if (routes.size() != 1) {
            throw new IllegalStateException("Subassembly must have exactly one effective ACTIVE process route: " + productCode);
        }
        ProcessRoute route = routes.get(0);
        if (route.getVersion() == null || route.getVersion() <= 0) {
            throw new IllegalStateException("Subassembly process route version must be positive: " + productCode);
        }
        if (route.getSteps() == null || route.getSteps().isEmpty() || !route.validateSequence().isValid()) {
            throw new IllegalStateException("Subassembly process route is invalid: " + productCode);
        }
        return route;
    }

    private String createChildWorkOrderNo(String parentNo, int sequence) {
        String suffix = "-B" + String.format("%03d", sequence);
        int maxPrefixLength = 100 - suffix.length();
        String prefix = parentNo.length() > maxPrefixLength
                ? parentNo.substring(0, maxPrefixLength)
                : parentNo;
        return prefix + suffix;
    }

    private void copyChildMetadata(WorkOrder child, WorkOrder owner, BomContext context, int sequence) {
        child.setParentWorkOrderId(owner.getId());
        child.setSplitRuleId(context.rule().getId());
        child.setSplitSequence(sequence);
        child.setSplitType("BY_BOM");
        child.setPriority(owner.getPriority());
        child.setCodeRuleId(owner.getCodeRuleId());
        child.setPlannedStartTime(owner.getPlannedStartTime());
        child.setPlannedEndTime(owner.getPlannedEndTime());
        applyBomSnapshot(child, context);
    }

    private MaterialRequirementItem createRequirementItem(BomItem item, BigDecimal quantity) {
        MaterialRequirementItem requirementItem = new MaterialRequirementItem();
        requirementItem.create(null, item.getMaterialCode(), item.getMaterialName(),
                quantity, item.getUnitCode(), item.getUnitName());
        requirementItem.setMaterialSpec(item.getMaterialSpec());
        requirementItem.setRemark(item.getRemark());
        return requirementItem;
    }

    private void saveRequirement(WorkOrder owner, List<MaterialRequirementItem> items, BomContext context) {
        if (items.isEmpty()) return;
        MaterialRequirement requirement = new MaterialRequirement();
        requirement.create("MR-" + UUID.randomUUID(), owner.getWorkOrderNo(),
                owner.getProductCode(), owner.getProductName(), owner.getQuantity());
        requirement.setBomId(context.bom().getId());
        requirement.setBomVersion(context.bom().getVersion());
        requirement.setBomEffectiveAt(context.effectiveAt());
        requirement.setWorkshopId(owner.getWorkshopId());
        requirement.setRequiredDate(owner.getPlannedStartTime());
        items.forEach(requirement::addItem);
        requirementRepository.save(requirement);
    }

    private BigDecimal calculateRequiredQuantity(BomItem item, int ownerQuantity) {
        Double quantity = item.getQuantity();
        Double scrapRate = item.getScrapRate();
        if (quantity == null || !Double.isFinite(quantity) || quantity <= 0) {
            throw new IllegalStateException("BOM item quantity must be positive and finite");
        }
        if (scrapRate != null && (!Double.isFinite(scrapRate) || scrapRate < 0 || scrapRate >= 1)) {
            throw new IllegalStateException("BOM item scrap rate must be between zero and one");
        }
        BigDecimal rate = scrapRate == null ? BigDecimal.ZERO : BigDecimal.valueOf(scrapRate);
        return BigDecimal.valueOf(quantity)
                .multiply(BigDecimal.valueOf(ownerQuantity))
                .divide(BigDecimal.ONE.subtract(rate), MathContext.DECIMAL128);
    }

    private void cancelParent(
            WorkOrder parent, WorkOrderSplitRule rule, BomBillOfMaterials bom, LocalDateTime effectiveAt) {
        parent.setSplitRuleId(rule.getId());
        parent.setSplitSequence(0);
        parent.setSplitType("BY_BOM");
        applyBomSnapshot(parent, new BomContext(rule, bom, effectiveAt, Map.of()));
        parent.setStatus(WorkOrder.WorkOrderStatus.CANCELLED);
        parent.setStatusCode(WorkOrder.WorkOrderStatus.CANCELLED.name());
        parent.setUpdatedAt(LocalDateTime.now());
        workOrderRepository.save(parent);
    }

    private void applyBomSnapshot(WorkOrder workOrder, BomContext context) {
        workOrder.setBomId(context.bom().getId());
        workOrder.setBomVersion(context.bom().getVersion());
        workOrder.setBomEffectiveAt(context.effectiveAt());
    }

    private static final class BomContext {
        private final WorkOrderSplitRule rule;
        private final BomBillOfMaterials bom;
        private final LocalDateTime effectiveAt;
        private final Map<String, List<BomItem>> childrenByParent;
        private final List<WorkOrder> children = new ArrayList<>();
        private int sequence;

        private BomContext(
                WorkOrderSplitRule rule, BomBillOfMaterials bom,
                LocalDateTime effectiveAt, Map<String, List<BomItem>> childrenByParent) {
            this.rule = rule;
            this.bom = bom;
            this.effectiveAt = effectiveAt;
            this.childrenByParent = childrenByParent;
        }

        private WorkOrderSplitRule rule() { return rule; }
        private BomBillOfMaterials bom() { return bom; }
        private LocalDateTime effectiveAt() { return effectiveAt; }
        private Map<String, List<BomItem>> childrenByParent() { return childrenByParent; }
        private List<WorkOrder> children() { return children; }
        private int nextSequence() { return ++sequence; }
    }
}
