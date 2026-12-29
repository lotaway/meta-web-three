package com.metawebthree.mes.domain.service;

import com.metawebthree.mes.domain.entity.ProcessRoute;
import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.WorkOrderSplitRule;
import com.metawebthree.mes.domain.repository.ProcessRouteRepository;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import com.metawebthree.mes.domain.repository.WorkOrderSplitRuleRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

@Service
@Transactional
public class WorkOrderSplitServiceImpl implements WorkOrderSplitService {

    private final WorkOrderSplitRuleRepository splitRuleRepository;
    private final WorkOrderRepository workOrderRepository;
    private final ProcessRouteRepository processRouteRepository;
    private final BomWorkOrderSplitter bomWorkOrderSplitter;

    @Autowired
    public WorkOrderSplitServiceImpl(
            WorkOrderSplitRuleRepository splitRuleRepository,
            WorkOrderRepository workOrderRepository,
            ProcessRouteRepository processRouteRepository,
            BomWorkOrderSplitter bomWorkOrderSplitter) {
        this.splitRuleRepository = splitRuleRepository;
        this.workOrderRepository = workOrderRepository;
        this.processRouteRepository = processRouteRepository;
        this.bomWorkOrderSplitter = bomWorkOrderSplitter;
    }

    public WorkOrderSplitServiceImpl(
            WorkOrderSplitRuleRepository splitRuleRepository,
            WorkOrderRepository workOrderRepository,
            ProcessRouteRepository processRouteRepository) {
        this(splitRuleRepository, workOrderRepository, processRouteRepository, null);
    }

    @Override
    public List<WorkOrder> splitWorkOrder(WorkOrder parentWorkOrder, Long splitRuleId) {
        return splitWorkOrder(parentWorkOrder, splitRuleId, null);
    }

    @Override
    public List<WorkOrder> splitWorkOrder(
            WorkOrder parentWorkOrder, Long splitRuleId, List<Integer> quantities) {
        validateSplitRequest(parentWorkOrder, splitRuleId);
        WorkOrderSplitRule rule = loadSplitRule(splitRuleId);
        if ("BY_BOM".equals(rule.getSplitType())) {
            if (quantities != null) throw new IllegalArgumentException("BOM split does not accept manual quantities");
            return splitByBom(parentWorkOrder, rule);
        }
        if ("BY_PROCESS".equals(rule.getSplitType())) {
            if (quantities != null) throw new IllegalArgumentException("Process split does not accept manual quantities");
            return splitByProcess(parentWorkOrder, rule);
        }
        return new WorkOrderPartition(workOrderRepository, splitRuleRepository)
                .execute(parentWorkOrder, splitRuleId, quantities);
    }

    private void validateSplitRequest(WorkOrder parentWorkOrder, Long splitRuleId) {
        if (parentWorkOrder == null || parentWorkOrder.getId() == null) {
            throw new IllegalArgumentException("Persisted parent work order is required");
        }
        if (splitRuleId == null) throw new IllegalArgumentException("Split rule ID must not be null");
    }

    private WorkOrderSplitRule loadSplitRule(Long splitRuleId) {
        return splitRuleRepository.findById(splitRuleId)
                .orElseThrow(() -> new IllegalArgumentException("Split rule not found: " + splitRuleId));
    }

    @Override
    public List<WorkOrder> splitByBom(WorkOrder parentWorkOrder, WorkOrderSplitRule splitRule) {
        if (bomWorkOrderSplitter == null) {
            throw new IllegalStateException("BOM work-order splitter is not configured");
        }
        return bomWorkOrderSplitter.split(parentWorkOrder, splitRule);
    }

    @Override
    public List<WorkOrder> splitByProcess(WorkOrder parentWorkOrder, WorkOrderSplitRule splitRule) {
        WorkOrder parent = lockParent(parentWorkOrder);
        validateProcessRule(parent, splitRule);
        String routeId = resolveRouteId(parent, splitRule);
        ProcessRoute route = findProcessRoute(routeId);
        validateProcessRoute(parent, route);
        List<ProcessRoute.ProcessStep> steps = resolveProcessSteps(route, splitRule);
        ProcessSplitContext context = new ProcessSplitContext(parent, splitRule, routeId, route, steps.size());
        List<WorkOrder> children = createProcessChildren(context, steps);
        persistProcessSplit(context, children);
        return children;
    }

    private WorkOrder lockParent(WorkOrder parentWorkOrder) {
        if (parentWorkOrder == null || parentWorkOrder.getId() == null) {
            throw new IllegalArgumentException("Persisted parent work order is required");
        }
        return workOrderRepository.findByIdForUpdate(parentWorkOrder.getId())
                .orElseThrow(() -> new IllegalArgumentException(
                        "Parent work order not found: " + parentWorkOrder.getId()));
    }

    private void validateProcessRule(WorkOrder parent, WorkOrderSplitRule rule) {
        if (rule == null) throw new IllegalArgumentException("Process split rule is required");
        WorkOrderPartition.validate(parent, rule);
        if (!"BY_PROCESS".equals(rule.getSplitType())) {
            throw new IllegalArgumentException("Process split requires a BY_PROCESS rule");
        }
        if (!WorkOrderPartition.conditionsMatch(parent, rule)) {
            throw new IllegalStateException("Work order does not satisfy split rule conditions");
        }
        List<WorkOrder> existing = workOrderRepository.findByParentWorkOrderId(parent.getId());
        if (existing != null && !existing.isEmpty()) {
            throw new IllegalStateException("Parent work order already has child work orders");
        }
        if (parent.getQuantity() == null || parent.getQuantity() <= 0) {
            throw new IllegalArgumentException("Parent work order must have positive quantity");
        }
    }

    private String resolveRouteId(WorkOrder parent, WorkOrderSplitRule rule) {
        String parentRouteId = parent.getProcessRouteId();
        String configuredRouteId = rule.getProcessRouteId();
        if (configuredRouteId != null && !configuredRouteId.isBlank()
                && parentRouteId != null && !parentRouteId.equals(configuredRouteId)) {
            throw new IllegalArgumentException("Split rule process route does not match parent work order route");
        }
        String routeId = configuredRouteId == null || configuredRouteId.isBlank()
                ? parentRouteId
                : configuredRouteId;
        if (routeId == null || routeId.isBlank()) {
            throw new IllegalArgumentException("A process route is required for BY_PROCESS split");
        }
        return routeId;
    }

    private ProcessRoute findProcessRoute(String routeId) {
        ProcessRoute route = null;
        try {
            route = processRouteRepository.findById(Long.valueOf(routeId)).orElse(null);
        } catch (NumberFormatException ignored) {
            route = null;
        }
        if (route == null) route = processRouteRepository.findByRouteCode(routeId).orElse(null);
        if (route == null) throw new IllegalArgumentException("Process route not found: " + routeId);
        return route;
    }

    private void validateProcessRoute(WorkOrder parent, ProcessRoute route) {
        if (route.getStatus() != ProcessRoute.RouteStatus.ACTIVE) {
            throw new IllegalStateException("Only ACTIVE process routes can be used for work-order splitting");
        }
        if (!Objects.equals(parent.getProductCode(), route.getProductCode())) {
            throw new IllegalArgumentException("Process route product does not match parent work order product");
        }
        LocalDateTime effectiveAt = parent.getPlannedStartTime() == null
                ? LocalDateTime.now()
                : parent.getPlannedStartTime();
        if (!route.isEffectiveAt(effectiveAt)) {
            throw new IllegalStateException("Process route is not effective at the planned work-order start time");
        }
        if (route.getVersion() == null || route.getVersion() <= 0) {
            throw new IllegalStateException("Process route version must be positive");
        }
    }

    private List<ProcessRoute.ProcessStep> resolveProcessSteps(
            ProcessRoute route, WorkOrderSplitRule rule) {
        ProcessRoute.ValidationResult validation = route.validateSequence();
        if (!validation.isValid()) {
            throw new IllegalStateException(String.join("; ", validation.getErrors()));
        }
        List<ProcessRoute.ProcessStep> steps = route.getSteps().stream()
                .sorted(Comparator.comparing(ProcessRoute.ProcessStep::getStepNo))
                .toList();
        if (steps.size() < 2) {
            throw new IllegalStateException("BY_PROCESS split requires at least two process steps");
        }
        Integer maxChildOrders = rule.getMaxChildOrders();
        if (maxChildOrders != null && steps.size() > maxChildOrders) {
            throw new IllegalArgumentException("Process step count exceeds maxChildOrders");
        }
        return steps;
    }

    private List<WorkOrder> createProcessChildren(
            ProcessSplitContext context, List<ProcessRoute.ProcessStep> steps) {
        List<WorkOrder> children = new ArrayList<>(steps.size());
        for (int index = 0; index < steps.size(); index++) {
            children.add(createProcessChild(context, steps.get(index), index + 1));
        }
        return children;
    }

    private WorkOrder createProcessChild(
            ProcessSplitContext context, ProcessRoute.ProcessStep step, int sequence) {
        validateProcessStep(step);
        WorkOrder parent = context.parent();
        WorkOrder child = new WorkOrder();
        child.createWithType(
                parent.getWorkOrderNo() + "-P" + String.format("%02d", sequence),
                parent.getProductCode(),
                parent.getProductName(),
                parent.getQuantity(),
                parent.getWorkshopId(),
                context.routeId(),
                parent.getTypeCode()
        );
        copyProcessStep(child, step, context.route(), context.stepCount());
        copySplitMetadata(child, parent, context.rule(), sequence);
        return child;
    }

    private void validateProcessStep(ProcessRoute.ProcessStep step) {
        if (step.getProcessCode() == null || step.getProcessCode().isBlank()) {
            throw new IllegalStateException("Process step " + step.getStepNo() + " has no process code");
        }
    }

    private void copyProcessStep(
            WorkOrder child, ProcessRoute.ProcessStep step, ProcessRoute route, int stepCount) {
        child.setProcessCode(step.getProcessCode());
        child.setProcessName(step.getProcessName());
        child.setProcessStepNo(step.getStepNo());
        child.setProcessStepCount(stepCount);
        child.setProcessRouteVersion(route.getVersion());
        child.setProcessWorkstationId(step.getWorkstationId());
        child.setProcessStandardTime(step.getStandardTime());
        child.setProcessQualityCheckpoint(step.getQualityCheckpoint());
        child.setProcessPredecessorStepNo(step.getPredecessorStepNo());
        child.setProcessSuccessorStepNo(step.getSuccessorStepNo());
    }

    private void copySplitMetadata(
            WorkOrder child, WorkOrder parent, WorkOrderSplitRule rule, int sequence) {
        child.setParentWorkOrderId(parent.getId());
        child.setSplitRuleId(rule.getId());
        child.setSplitSequence(sequence);
        child.setSplitType("BY_PROCESS");
        child.setPriority(parent.getPriority());
        child.setCodeRuleId(parent.getCodeRuleId());
        child.setPlannedStartTime(parent.getPlannedStartTime());
        child.setPlannedEndTime(parent.getPlannedEndTime());
    }

    private void persistProcessSplit(ProcessSplitContext context, List<WorkOrder> children) {
        children.forEach(workOrderRepository::save);
        WorkOrder parent = context.parent();
        parent.setProcessRouteId(context.routeId());
        parent.setProcessRouteVersion(context.route().getVersion());
        parent.setProcessStepCount(context.stepCount());
        parent.setSplitRuleId(context.rule().getId());
        parent.setSplitSequence(0);
        parent.setSplitType("BY_PROCESS");
        parent.setStatus(WorkOrder.WorkOrderStatus.CANCELLED);
        parent.setStatusCode(WorkOrder.WorkOrderStatus.CANCELLED.name());
        parent.setUpdatedAt(LocalDateTime.now());
        workOrderRepository.save(parent);
    }

    @Override
    public List<WorkOrder> splitManually(
            WorkOrder parentWorkOrder, WorkOrderSplitRule splitRule, List<Integer> quantities) {
        if (splitRule == null || !"MANUAL".equals(splitRule.getSplitType())) {
            throw new IllegalArgumentException("Manual split requires a MANUAL rule");
        }
        return new WorkOrderPartition(workOrderRepository, splitRuleRepository)
                .execute(parentWorkOrder, splitRule.getId(), quantities);
    }

    @Override
    public List<WorkOrder> getChildWorkOrders(Long parentWorkOrderId) {
        return workOrderRepository.findByParentWorkOrderId(parentWorkOrderId);
    }

    @Override
    public WorkOrder mergeChildWorkOrders(Long parentWorkOrderId) {
        WorkOrder parent = lockMergeParent(parentWorkOrderId);
        List<WorkOrder> children = loadMergeChildren(parentWorkOrderId);
        String splitType = validateMerge(parent, children);
        int completedQuantity = aggregateCompletedQuantity(parent, children, splitType);
        TimeRange timeRange = TimeRange.from(children);
        return saveMergedParent(parent, completedQuantity, timeRange);
    }

    private WorkOrder lockMergeParent(Long parentWorkOrderId) {
        if (parentWorkOrderId == null) throw new IllegalArgumentException("Parent work order ID must not be null");
        return workOrderRepository.findByIdForUpdate(parentWorkOrderId)
                .orElseThrow(() -> new IllegalArgumentException("Parent work order not found: " + parentWorkOrderId));
    }

    private List<WorkOrder> loadMergeChildren(Long parentWorkOrderId) {
        List<WorkOrder> children = workOrderRepository.findByParentWorkOrderId(parentWorkOrderId);
        if (children == null || children.isEmpty()) {
            throw new IllegalStateException("Parent work order has no child work orders");
        }
        return children;
    }

    private String validateMerge(WorkOrder parent, List<WorkOrder> children) {
        validateMergeParent(parent);
        String splitType = children.get(0).getSplitType();
        if (!Objects.equals(parent.getSplitType(), splitType)) {
            throw new IllegalStateException("Parent and child split strategies do not match");
        }
        if (!"BY_PROCESS".equals(splitType) && !"BY_QUANTITY".equals(splitType) && !"MANUAL".equals(splitType)) {
            throw new UnsupportedOperationException("Merge is not implemented for split type: " + splitType);
        }
        children.forEach(child -> validateMergeChild(parent, child, splitType));
        if ("BY_PROCESS".equals(splitType)) validateProcessSnapshot(parent, children);
        return splitType;
    }

    private void validateMergeParent(WorkOrder parent) {
        String status = parent.getStatus() == null ? null : parent.getStatus().name();
        if (!"CANCELLED".equals(status) && !"COMPLETED".equals(status)) {
            throw new IllegalStateException("Only split parent work orders can be merged");
        }
        if (parent.getQuantity() == null || parent.getQuantity() <= 0) {
            throw new IllegalStateException("Parent work order must have a positive quantity");
        }
    }

    private void validateMergeChild(WorkOrder parent, WorkOrder child, String splitType) {
        if (!Objects.equals(parent.getId(), child.getParentWorkOrderId())
                || !Objects.equals(splitType, child.getSplitType())
                || !Objects.equals(parent.getSplitRuleId(), child.getSplitRuleId())) {
            throw new IllegalStateException("Parent contains inconsistent split metadata");
        }
        if (child.getStatus() != WorkOrder.WorkOrderStatus.COMPLETED) {
            throw new IllegalStateException("All child work orders must be COMPLETED before merge");
        }
    }

    private void validateProcessSnapshot(WorkOrder parent, List<WorkOrder> children) {
        Set<Integer> processSteps = new HashSet<>();
        Set<Integer> splitSequences = new HashSet<>();
        ProcessSnapshot snapshot = ProcessSnapshot.from(children.get(0));
        children.forEach(child -> validateProcessChild(child, snapshot, processSteps, splitSequences));
        snapshot.validate(parent, children.size(), processSteps, splitSequences);
    }

    private void validateProcessChild(
            WorkOrder child,
            ProcessSnapshot snapshot,
            Set<Integer> processSteps,
            Set<Integer> splitSequences) {
        if (child.getProcessStepNo() == null || !processSteps.add(child.getProcessStepNo())
                || child.getSplitSequence() == null || !splitSequences.add(child.getSplitSequence())) {
            throw new IllegalStateException("Process child work orders must have unique process and split sequence numbers");
        }
        if (child.getProcessCode() == null || child.getProcessCode().isBlank() || !snapshot.matches(child)) {
            throw new IllegalStateException("Process child work orders must use a complete, consistent route snapshot");
        }
    }

    private int aggregateCompletedQuantity(WorkOrder parent, List<WorkOrder> children, String splitType) {
        long completed = "BY_PROCESS".equals(splitType)
                ? minimumProcessCompletedQuantity(children)
                : sumChildCompletedQuantity(children);
        if (completed > parent.getQuantity()) {
            throw new IllegalStateException("Merged completed quantity exceeds parent quantity");
        }
        return Math.toIntExact(completed);
    }

    private long minimumProcessCompletedQuantity(List<WorkOrder> children) {
        return children.stream()
                .mapToLong(child -> readCompletedQuantity(child))
                .min()
                .orElseThrow(() -> new IllegalStateException("Process split has no completed children"));
    }

    private long sumChildCompletedQuantity(List<WorkOrder> children) {
        return children.stream().mapToLong(this::readCompletedQuantity).sum();
    }

    private int readCompletedQuantity(WorkOrder child) {
        int quantity = child.getCompletedQuantity() == null ? 0 : child.getCompletedQuantity();
        if (quantity < 0) throw new IllegalStateException("Child completed quantity must not be negative");
        return quantity;
    }

    private WorkOrder saveMergedParent(WorkOrder parent, int completedQuantity, TimeRange timeRange) {
        parent.setCompletedQuantity(completedQuantity);
        parent.setActualStartTime(timeRange.start());
        parent.setActualEndTime(timeRange.end() == null ? LocalDateTime.now() : timeRange.end());
        parent.setStatus(WorkOrder.WorkOrderStatus.COMPLETED);
        parent.setStatusCode(WorkOrder.WorkOrderStatus.COMPLETED.name());
        parent.setUpdatedAt(LocalDateTime.now());
        return workOrderRepository.save(parent);
    }

    @Override
    public boolean validateSplitConditions(WorkOrder workOrder, WorkOrderSplitRule splitRule) {
        return WorkOrderPartition.conditionsMatch(workOrder, splitRule);
    }

    private record ProcessSplitContext(
            WorkOrder parent,
            WorkOrderSplitRule rule,
            String routeId,
            ProcessRoute route,
            int stepCount) {}

    private record ProcessSnapshot(String routeId, Integer routeVersion, Integer stepCount) {
        private static ProcessSnapshot from(WorkOrder child) {
            return new ProcessSnapshot(
                    child.getProcessRouteId(),
                    child.getProcessRouteVersion(),
                    child.getProcessStepCount());
        }

        private boolean matches(WorkOrder child) {
            return Objects.equals(routeId, child.getProcessRouteId())
                    && Objects.equals(routeVersion, child.getProcessRouteVersion())
                    && Objects.equals(stepCount, child.getProcessStepCount());
        }

        private void validate(
                WorkOrder parent,
                int childCount,
                Set<Integer> processSteps,
                Set<Integer> splitSequences) {
            if (stepCount == null || childCount != stepCount || processSteps.size() != stepCount
                    || splitSequences.size() != stepCount
                    || splitSequences.stream().mapToInt(Integer::intValue).min().orElse(0) != 1
                    || splitSequences.stream().mapToInt(Integer::intValue).max().orElse(0) != stepCount
                    || !Objects.equals(parent.getProcessRouteId(), routeId)
                    || !Objects.equals(parent.getProcessRouteVersion(), routeVersion)
                    || !Objects.equals(parent.getProcessStepCount(), stepCount)) {
                throw new IllegalStateException("Process child work orders do not cover the complete route snapshot");
            }
        }
    }

    private record TimeRange(LocalDateTime start, LocalDateTime end) {
        private static TimeRange from(List<WorkOrder> children) {
            LocalDateTime start = null;
            LocalDateTime end = null;
            for (WorkOrder child : children) {
                if (child.getActualStartTime() != null
                        && (start == null || child.getActualStartTime().isBefore(start))) {
                    start = child.getActualStartTime();
                }
                if (child.getActualEndTime() != null
                        && (end == null || child.getActualEndTime().isAfter(end))) {
                    end = child.getActualEndTime();
                }
            }
            return new TimeRange(start, end);
        }
    }
}
