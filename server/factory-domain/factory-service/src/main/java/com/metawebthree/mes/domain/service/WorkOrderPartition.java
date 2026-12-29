package com.metawebthree.mes.domain.service;

import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.WorkOrderSplitRule;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import com.metawebthree.mes.domain.repository.WorkOrderSplitRuleRepository;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class WorkOrderPartition {

    private static final String SUPPORTED_SPLIT_TYPES = "BY_QUANTITY, MANUAL";

    private final WorkOrderRepository orders;
    private final WorkOrderSplitRuleRepository rules;

    public WorkOrderPartition(WorkOrderRepository orders, WorkOrderSplitRuleRepository rules) {
        this.orders = orders;
        this.rules = rules;
    }

    public static void validate(WorkOrder parent, WorkOrderSplitRule rule) {
        validateRequiredEntities(parent, rule);
        validateParentState(parent);
        validateRuleEnabled(rule);
    }

    private static void validateRequiredEntities(WorkOrder parent, WorkOrderSplitRule rule) {
        if (parent == null) throw new IllegalArgumentException("Parent work order must not be null");
        if (rule == null) throw new IllegalArgumentException("Split rule must not be null");
    }

    private static void validateParentState(WorkOrder parent) {
        if (parent.getStatus() != WorkOrder.WorkOrderStatus.DRAFT) {
            throw new IllegalStateException("Only DRAFT work orders can be split");
        }
        if (parent.getCompletedQuantity() != null && parent.getCompletedQuantity() > 0) {
            throw new IllegalStateException("Work order with completed production cannot be split");
        }
    }

    private static void validateRuleEnabled(WorkOrderSplitRule rule) {
        if (rule.getEnabled() == null || !rule.getEnabled()) {
            throw new IllegalArgumentException("Persisted enabled split rule is required");
        }
    }

    public List<WorkOrder> execute(
            WorkOrder parentWorkOrder, Long splitRuleId, List<Integer> quantities) {
        validateRequest(parentWorkOrder, splitRuleId);
        WorkOrderSplitRule rule = loadRule(splitRuleId);
        WorkOrder parent = lockParent(parentWorkOrder.getId());
        validate(parent, rule);
        validateConditions(parent, rule);
        rejectIfChildrenExist(parent.getId());
        List<WorkOrder> children = deriveByRule(parent, rule, quantities);
        persistSplit(parent, rule, children);
        return children;
    }

    private void validateRequest(WorkOrder parent, Long splitRuleId) {
        if (parent == null || parent.getId() == null) {
            throw new IllegalArgumentException("Persisted parent work order is required");
        }
        if (splitRuleId == null) throw new IllegalArgumentException("Split rule ID must not be null");
    }

    private WorkOrderSplitRule loadRule(Long splitRuleId) {
        return rules.findById(splitRuleId)
                .orElseThrow(() -> new IllegalArgumentException("Split rule not found: " + splitRuleId));
    }

    private WorkOrder lockParent(Long parentId) {
        return orders.findByIdForUpdate(parentId)
                .orElseThrow(() -> new IllegalArgumentException("Parent work order not found: " + parentId));
    }

    private void validateConditions(WorkOrder parent, WorkOrderSplitRule rule) {
        if (!conditionsMatch(parent, rule)) {
            throw new IllegalStateException("Work order does not satisfy split rule conditions");
        }
    }

    private void rejectIfChildrenExist(Long parentId) {
        List<WorkOrder> existing = orders.findByParentWorkOrderId(parentId);
        if (existing != null && !existing.isEmpty()) {
            throw new IllegalStateException(
                    "Work order " + parentId + " already has " + existing.size() + " child work orders");
        }
    }

    private List<WorkOrder> deriveByRule(
            WorkOrder parent, WorkOrderSplitRule rule, List<Integer> quantities) {
        if ("BY_QUANTITY".equals(rule.getSplitType())) return buildByQuantity(parent, rule, quantities);
        if ("MANUAL".equals(rule.getSplitType())) return buildManual(parent, rule, quantities);
        throw new UnsupportedOperationException(
                "Split strategy '" + rule.getSplitType() + "' is not implemented. Supported: "
                        + SUPPORTED_SPLIT_TYPES);
    }

    private List<WorkOrder> buildByQuantity(
            WorkOrder parent, WorkOrderSplitRule rule, List<Integer> quantities) {
        if (quantities != null) {
            throw new IllegalArgumentException("Batch split does not accept manual quantities");
        }
        int total = requirePositiveParentQuantity(parent);
        int batch = requirePositiveBatchSize(rule);
        return deriveChildren(parent, rule, createBatchQuantities(total, batch));
    }

    private int requirePositiveParentQuantity(WorkOrder parent) {
        Integer quantity = parent.getQuantity();
        if (quantity == null || quantity <= 0) {
            throw new IllegalArgumentException("Parent work order must have positive quantity");
        }
        return quantity;
    }

    private int requirePositiveBatchSize(WorkOrderSplitRule rule) {
        Integer quantity = rule.getSplitQuantity();
        if (quantity == null || quantity <= 0) {
            throw new IllegalArgumentException("Positive splitQuantity is required");
        }
        return quantity;
    }

    private List<Integer> createBatchQuantities(int total, int batch) {
        int childCount = (int) Math.ceil((double) total / batch);
        List<Integer> quantities = new ArrayList<>(childCount);
        int remaining = total;
        for (int index = 0; index < childCount; index++) {
            int quantity = Math.min(batch, remaining);
            quantities.add(quantity);
            remaining -= quantity;
        }
        return quantities;
    }

    private List<WorkOrder> buildManual(
            WorkOrder parent, WorkOrderSplitRule rule, List<Integer> quantities) {
        validateManualQuantities(quantities);
        return deriveChildren(parent, rule, quantities);
    }

    private static void validateManualQuantities(List<Integer> quantities) {
        if (quantities == null || quantities.size() < 2) {
            throw new IllegalArgumentException("Manual split requires at least two child quantities");
        }
    }

    private static List<WorkOrder> deriveChildren(
            WorkOrder parent, WorkOrderSplitRule rule, List<Integer> quantities) {
        validateQuantities(parent, rule, quantities);
        List<WorkOrder> children = new ArrayList<>(quantities.size());
        for (int index = 0; index < quantities.size(); index++) {
            children.add(createChild(parent, rule, quantities.get(index), index + 1));
        }
        return children;
    }

    private static void validateQuantities(
            WorkOrder parent, WorkOrderSplitRule rule, List<Integer> quantities) {
        int total = parent.getQuantity() == null ? 0 : parent.getQuantity();
        if (total <= 0 || quantities == null || quantities.isEmpty()) {
            throw new IllegalArgumentException("Split requires positive parent and child quantities");
        }
        if (sumQuantities(quantities) != total) {
            throw new IllegalArgumentException("Child work order quantities must sum up to parent quantity");
        }
        validateChildCount(rule, quantities.size());
    }

    private static long sumQuantities(List<Integer> quantities) {
        long total = 0;
        for (Integer quantity : quantities) {
            if (quantity == null || quantity <= 0) {
                throw new IllegalArgumentException("Child work order quantity must be positive");
            }
            total += quantity;
        }
        return total;
    }

    private static void validateChildCount(WorkOrderSplitRule rule, int count) {
        Integer max = rule.getMaxChildOrders();
        if (max != null && count > max) {
            throw new IllegalArgumentException("Child work order count exceeds maxChildOrders");
        }
    }

    private static WorkOrder createChild(
            WorkOrder parent, WorkOrderSplitRule rule, int quantity, int sequence) {
        WorkOrder child = new WorkOrder();
        child.createWithType(
                childWorkOrderNo(parent.getWorkOrderNo(), sequence),
                parent.getProductCode(),
                parent.getProductName(),
                quantity,
                parent.getWorkshopId(),
                parent.getProcessRouteId(),
                parent.getTypeCode()
        );
        copyChildMetadata(child, parent, rule, sequence);
        return child;
    }

    private static void copyChildMetadata(
            WorkOrder child, WorkOrder parent, WorkOrderSplitRule rule, int sequence) {
        child.setParentWorkOrderId(parent.getId());
        child.setSplitRuleId(rule.getId());
        child.setSplitSequence(sequence);
        child.setSplitType(rule.getSplitType());
        child.setPriority(parent.getPriority());
        child.setCodeRuleId(parent.getCodeRuleId());
        child.setPlannedStartTime(parent.getPlannedStartTime());
        child.setPlannedEndTime(parent.getPlannedEndTime());
    }

    private static String childWorkOrderNo(String parentNo, int sequence) {
        return parentNo + "-S" + String.format("%02d", sequence);
    }

    private void persistSplit(WorkOrder parent, WorkOrderSplitRule rule, List<WorkOrder> children) {
        children.forEach(orders::save);
        parent.setSplitRuleId(rule.getId());
        parent.setSplitSequence(0);
        parent.setSplitType(rule.getSplitType());
        parent.setStatus(WorkOrder.WorkOrderStatus.CANCELLED);
        parent.setStatusCode(WorkOrder.WorkOrderStatus.CANCELLED.name());
        parent.setUpdatedAt(LocalDateTime.now());
        orders.save(parent);
    }

    static boolean conditionsMatch(WorkOrder order, WorkOrderSplitRule rule) {
        List<WorkOrderSplitRule.SplitCondition> conditions = rule.getConditions();
        if (conditions == null || conditions.isEmpty()) return true;
        for (WorkOrderSplitRule.SplitCondition condition : conditions) {
            if (!isAndCondition(condition)) throw new IllegalArgumentException("Unsupported split condition logic");
            Long actual = resolveField(order, condition.getField());
            Long expected = resolveExpected(condition);
            if (actual == null || expected == null || !compare(actual, expected, condition.getOperator())) {
                return false;
            }
        }
        return true;
    }

    private static boolean isAndCondition(WorkOrderSplitRule.SplitCondition condition) {
        return condition.getLogic() == null || "AND".equalsIgnoreCase(condition.getLogic());
    }

    private static Long resolveExpected(WorkOrderSplitRule.SplitCondition condition) {
        if (condition.getValue() == null) return null;
        return toLong(condition.getValue(), condition.getField());
    }

    private static Long resolveField(WorkOrder order, String field) {
        if (field == null) throw new IllegalArgumentException("Split condition field must not be null");
        return switch (field) {
            case "quantity" -> order.getQuantity() == null ? null : order.getQuantity().longValue();
            case "completedQuantity", "completed_quantity" ->
                    order.getCompletedQuantity() == null ? null : order.getCompletedQuantity().longValue();
            default -> throw new IllegalArgumentException("Unsupported split condition field: " + field);
        };
    }

    private static long toLong(Object value, String field) {
        if (value instanceof Number number) return number.longValue();
        try {
            return Long.parseLong(String.valueOf(value));
        } catch (NumberFormatException error) {
            throw new IllegalArgumentException(
                    "Split condition value for field '" + field + "' is not numeric", error);
        }
    }

    private static boolean compare(Long actual, long expected, String operator) {
        if (actual == null) return false;
        String normalized = operator == null ? "EQ" : operator.toUpperCase(Locale.ROOT);
        return switch (normalized) {
            case "EQ" -> actual == expected;
            case "GTE" -> actual >= expected;
            case "GT" -> actual > expected;
            case "LTE" -> actual <= expected;
            case "LT" -> actual < expected;
            default -> throw new IllegalArgumentException("Unsupported split condition operator: " + operator);
        };
    }

    public static List<WorkOrder> preview(
            WorkOrder parent, WorkOrderSplitRule rule, List<Integer> quantities) {
        validate(parent, rule);
        if (!conditionsMatch(parent, rule)) {
            throw new IllegalStateException("Work order does not satisfy split rule conditions");
        }
        return deriveByRulePreview(parent, rule, quantities);
    }

    private static List<WorkOrder> deriveByRulePreview(
            WorkOrder parent, WorkOrderSplitRule rule, List<Integer> quantities) {
        if ("BY_QUANTITY".equals(rule.getSplitType())) {
            return deriveChildren(parent, rule, createPreviewBatchQuantities(parent, rule));
        }
        if ("MANUAL".equals(rule.getSplitType())) {
            validateManualQuantities(quantities);
            return deriveChildren(parent, rule, quantities);
        }
        throw new UnsupportedOperationException("Preview only supports BY_QUANTITY and MANUAL split types");
    }

    private static List<Integer> createPreviewBatchQuantities(
            WorkOrder parent, WorkOrderSplitRule rule) {
        int total = parent.getQuantity() == null ? 0 : parent.getQuantity();
        if (total <= 0) throw new IllegalArgumentException("Parent work order must have positive quantity");
        Integer batch = rule.getSplitQuantity();
        if (batch == null || batch <= 0) throw new IllegalArgumentException("Split rule must have positive splitQuantity");
        int childCount = (int) Math.ceil((double) total / batch);
        List<Integer> quantities = new ArrayList<>(childCount);
        int remaining = total;
        for (int index = 0; index < childCount; index++) {
            int quantity = Math.min(batch, remaining);
            quantities.add(quantity);
            remaining -= quantity;
        }
        return quantities;
    }
}
