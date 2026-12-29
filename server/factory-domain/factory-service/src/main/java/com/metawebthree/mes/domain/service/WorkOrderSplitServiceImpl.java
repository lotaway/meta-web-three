package com.metawebthree.mes.domain.service;

import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.WorkOrderSplitRule;
import com.metawebthree.mes.domain.entity.ProcessRoute;
import com.metawebthree.mes.domain.repository.ProcessRouteRepository;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import com.metawebthree.mes.domain.repository.WorkOrderSplitRuleRepository;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

@Service
@Transactional
public class WorkOrderSplitServiceImpl implements WorkOrderSplitService {

    private final WorkOrderSplitRuleRepository splitRuleRepository;
    private final WorkOrderRepository workOrderRepository;
    private final ProcessRouteRepository processRouteRepository;

    public WorkOrderSplitServiceImpl(
            WorkOrderSplitRuleRepository splitRuleRepository,
            WorkOrderRepository workOrderRepository,
            ProcessRouteRepository processRouteRepository) {
        this.splitRuleRepository = splitRuleRepository;
        this.workOrderRepository = workOrderRepository;
        this.processRouteRepository = processRouteRepository;
    }

    @Override
    public List<WorkOrder> splitWorkOrder(WorkOrder parentWorkOrder, Long splitRuleId) {
        return splitWorkOrder(parentWorkOrder, splitRuleId, null);
    }

    @Override
    public List<WorkOrder> splitWorkOrder(
            WorkOrder parentWorkOrder, Long splitRuleId, List<Integer> quantities) {
        if (parentWorkOrder == null || parentWorkOrder.getId() == null) {
            throw new IllegalArgumentException("Persisted parent work order is required");
        }
        if (splitRuleId == null) {
            throw new IllegalArgumentException("Split rule ID must not be null");
        }
        WorkOrderSplitRule rule = splitRuleRepository.findById(splitRuleId)
                .orElseThrow(() -> new IllegalArgumentException("Split rule not found: " + splitRuleId));
        if ("BY_BOM".equals(rule.getSplitType())) {
            if (quantities != null) {
                throw new IllegalArgumentException("BOM split does not accept manual quantities");
            }
            return splitByBom(parentWorkOrder, rule);
        }
        if ("BY_PROCESS".equals(rule.getSplitType())) {
            if (quantities != null) {
                throw new IllegalArgumentException("Process split does not accept manual quantities");
            }
            return splitByProcess(parentWorkOrder, rule);
        }
        return new WorkOrderPartition(workOrderRepository, splitRuleRepository)
                .execute(parentWorkOrder, splitRuleId, quantities);
    }

    @Override
    public List<WorkOrder> splitByBom(WorkOrder parentWorkOrder, WorkOrderSplitRule splitRule) {
        throw new UnsupportedOperationException(
                "BY_BOM split strategy is not yet implemented. "
                + "Real BOM expansion requires material structure resolution "
                + "(version, effective time, unit conversion and scrap rate). "
                + "See TODO.md for planned implementation.");
    }

    @Override
    public List<WorkOrder> splitByProcess(WorkOrder parentWorkOrder, WorkOrderSplitRule splitRule) {
        if (parentWorkOrder == null || parentWorkOrder.getId() == null) {
            throw new IllegalArgumentException("Persisted parent work order is required");
        }
        WorkOrder parent = workOrderRepository.findByIdForUpdate(parentWorkOrder.getId())
                .orElseThrow(() -> new IllegalArgumentException("Parent work order not found: " + parentWorkOrder.getId()));
        WorkOrderPartition.validate(parent, splitRule);
        if (!WorkOrderPartition.conditionsMatch(parent, splitRule)) {
            throw new IllegalStateException("Work order does not satisfy split rule conditions");
        }
        if (!"BY_PROCESS".equals(splitRule.getSplitType())) {
            throw new IllegalArgumentException("Process split requires a BY_PROCESS rule");
        }
        List<WorkOrder> existing = workOrderRepository.findByParentWorkOrderId(parent.getId());
        if (existing != null && !existing.isEmpty()) {
            throw new IllegalStateException("Parent work order already has child work orders");
        }
        if (parent.getQuantity() == null || parent.getQuantity() <= 0) {
            throw new IllegalArgumentException("Parent work order must have positive quantity");
        }

        String parentRouteId = parent.getProcessRouteId();
        String configuredRouteId = splitRule.getProcessRouteId();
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

        ProcessRoute route = null;
        try {
            route = processRouteRepository.findById(Long.valueOf(routeId)).orElse(null);
        } catch (NumberFormatException ignored) {
            route = null;
        }
        if (route == null) {
            route = processRouteRepository.findByRouteCode(routeId).orElse(null);
        }
        if (route == null) {
            throw new IllegalArgumentException("Process route not found: " + routeId);
        }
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
        Integer maxChildOrders = splitRule.getMaxChildOrders();
        if (maxChildOrders != null && steps.size() > maxChildOrders) {
            throw new IllegalArgumentException("Process step count exceeds maxChildOrders");
        }
        if (route.getVersion() == null || route.getVersion() <= 0) {
            throw new IllegalStateException("Process route version must be positive");
        }

        List<WorkOrder> children = new ArrayList<>(steps.size());
        int sequence = 1;
        for (ProcessRoute.ProcessStep step : steps) {
            if (step.getProcessCode() == null || step.getProcessCode().isBlank()) {
                throw new IllegalStateException("Process step " + step.getStepNo() + " has no process code");
            }
            WorkOrder child = new WorkOrder();
            child.createWithType(
                    parent.getWorkOrderNo() + "-P" + String.format("%02d", sequence),
                    parent.getProductCode(),
                    parent.getProductName(),
                    parent.getQuantity(),
                    parent.getWorkshopId(),
                    routeId,
                    parent.getTypeCode()
            );
            child.setParentWorkOrderId(parent.getId());
            child.setSplitRuleId(splitRule.getId());
            child.setSplitSequence(sequence);
            child.setSplitType("BY_PROCESS");
            child.setProcessCode(step.getProcessCode());
            child.setProcessName(step.getProcessName());
            child.setProcessStepNo(step.getStepNo());
            child.setProcessStepCount(steps.size());
            child.setProcessRouteVersion(route.getVersion());
            child.setProcessWorkstationId(step.getWorkstationId());
            child.setProcessStandardTime(step.getStandardTime());
            child.setProcessQualityCheckpoint(step.getQualityCheckpoint());
            child.setProcessPredecessorStepNo(step.getPredecessorStepNo());
            child.setProcessSuccessorStepNo(step.getSuccessorStepNo());
            child.setPriority(parent.getPriority());
            child.setCodeRuleId(parent.getCodeRuleId());
            child.setPlannedStartTime(parent.getPlannedStartTime());
            child.setPlannedEndTime(parent.getPlannedEndTime());
            children.add(child);
            sequence++;
        }

        for (WorkOrder child : children) {
            workOrderRepository.save(child);
        }
        parent.setProcessRouteId(routeId);
        parent.setProcessRouteVersion(route.getVersion());
        parent.setProcessStepCount(steps.size());
        parent.setSplitRuleId(splitRule.getId());
        parent.setSplitSequence(0);
        parent.setSplitType("BY_PROCESS");
        parent.setStatus(WorkOrder.WorkOrderStatus.CANCELLED);
        parent.setStatusCode(WorkOrder.WorkOrderStatus.CANCELLED.name());
        parent.setUpdatedAt(LocalDateTime.now());
        workOrderRepository.save(parent);
        return children;
    }

    @Override
    public List<WorkOrder> splitManually(WorkOrder parentWorkOrder, WorkOrderSplitRule splitRule,
                                           List<Integer> quantities) {
        if (splitRule == null || !"MANUAL".equals(splitRule.getSplitType()))
            throw new IllegalArgumentException("Manual split requires a MANUAL rule");
        return new WorkOrderPartition(workOrderRepository, splitRuleRepository)
                .execute(parentWorkOrder, splitRule.getId(), quantities);
    }

    @Override
    public List<WorkOrder> getChildWorkOrders(Long parentWorkOrderId) {
        return workOrderRepository.findByParentWorkOrderId(parentWorkOrderId);
    }

    @Override
    public WorkOrder mergeChildWorkOrders(Long parentWorkOrderId) {
        if (parentWorkOrderId == null) {
            throw new IllegalArgumentException("Parent work order ID must not be null");
        }
        WorkOrder parent = workOrderRepository.findByIdForUpdate(parentWorkOrderId)
                .orElseThrow(() -> new IllegalArgumentException("Parent work order not found: " + parentWorkOrderId));
        List<WorkOrder> children = workOrderRepository.findByParentWorkOrderId(parentWorkOrderId);
        if (children == null || children.isEmpty()) {
            throw new IllegalStateException("Parent work order has no child work orders");
        }
        String parentStatus = parent.getStatus() == null ? null : parent.getStatus().name();
        if (!"CANCELLED".equals(parentStatus) && !"COMPLETED".equals(parentStatus)) {
            throw new IllegalStateException("Only split parent work orders can be merged");
        }
        if (parent.getQuantity() == null || parent.getQuantity() <= 0) {
            throw new IllegalStateException("Parent work order must have a positive quantity");
        }
        String splitType = children.get(0).getSplitType();
        boolean processSplit = "BY_PROCESS".equals(splitType);
        if (!Objects.equals(parent.getSplitType(), splitType)) {
            throw new IllegalStateException("Parent and child split strategies do not match");
        }
        if (!processSplit && !"BY_QUANTITY".equals(splitType) && !"MANUAL".equals(splitType)) {
            throw new UnsupportedOperationException("Merge is not implemented for split type: " + splitType);
        }
        long completedQuantity = processSplit ? Long.MAX_VALUE : 0;
        LocalDateTime actualStart = null;
        LocalDateTime actualEnd = null;
        Set<Integer> processSteps = new HashSet<>();
        Set<Integer> splitSequences = new HashSet<>();
        String processRouteId = null;
        Integer processRouteVersion = null;
        Integer processStepCount = null;
        for (WorkOrder child : children) {
            if (!Objects.equals(parentWorkOrderId, child.getParentWorkOrderId())) {
                throw new IllegalStateException("Child work order has an invalid parent reference");
            }
            if (!Objects.equals(splitType, child.getSplitType())
                    || !Objects.equals(parent.getSplitRuleId(), child.getSplitRuleId())) {
                throw new IllegalStateException("Parent contains inconsistent split metadata");
            }
            if (child.getStatus() != WorkOrder.WorkOrderStatus.COMPLETED) {
                throw new IllegalStateException("All child work orders must be COMPLETED before merge");
            }
            int childCompleted = child.getCompletedQuantity() == null ? 0 : child.getCompletedQuantity();
            if (processSplit) {
                if (child.getProcessStepNo() == null || !processSteps.add(child.getProcessStepNo())
                        || child.getSplitSequence() == null || !splitSequences.add(child.getSplitSequence())) {
                    throw new IllegalStateException("Process child work orders must have unique process and split sequence numbers");
                }
                if (child.getProcessCode() == null || child.getProcessCode().isBlank()) {
                    throw new IllegalStateException("Process child work order is missing its process code");
                }
                if (processRouteId == null) {
                    processRouteId = child.getProcessRouteId();
                    processRouteVersion = child.getProcessRouteVersion();
                    processStepCount = child.getProcessStepCount();
                } else if (!Objects.equals(processRouteId, child.getProcessRouteId())
                        || !Objects.equals(processRouteVersion, child.getProcessRouteVersion())
                        || !Objects.equals(processStepCount, child.getProcessStepCount())) {
                    throw new IllegalStateException("Process child work orders must use the same route snapshot");
                }
                completedQuantity = Math.min(completedQuantity, childCompleted);
            } else {
                completedQuantity += childCompleted;
            }
            if (child.getActualStartTime() != null
                    && (actualStart == null || child.getActualStartTime().isBefore(actualStart))) {
                actualStart = child.getActualStartTime();
            }
            if (child.getActualEndTime() != null
                    && (actualEnd == null || child.getActualEndTime().isAfter(actualEnd))) {
                actualEnd = child.getActualEndTime();
            }
        }
        if (processSplit && (processStepCount == null || children.size() != processStepCount
                || processSteps.size() != processStepCount || splitSequences.size() != processStepCount
                || splitSequences.stream().mapToInt(Integer::intValue).min().orElse(0) != 1
                || splitSequences.stream().mapToInt(Integer::intValue).max().orElse(0) != processStepCount
                || !Objects.equals(parent.getProcessRouteId(), processRouteId)
                || !Objects.equals(parent.getProcessRouteVersion(), processRouteVersion)
                || !Objects.equals(parent.getProcessStepCount(), processStepCount))) {
            throw new IllegalStateException("Process child work orders do not cover the complete route snapshot");
        }
        if (completedQuantity > parent.getQuantity()) {
            throw new IllegalStateException("Merged completed quantity exceeds parent quantity");
        }
        parent.setCompletedQuantity(Math.toIntExact(completedQuantity));
        parent.setActualStartTime(actualStart);
        parent.setActualEndTime(actualEnd == null ? java.time.LocalDateTime.now() : actualEnd);
        parent.setStatus(WorkOrder.WorkOrderStatus.COMPLETED);
        parent.setStatusCode(WorkOrder.WorkOrderStatus.COMPLETED.name());
        parent.setUpdatedAt(java.time.LocalDateTime.now());
        return workOrderRepository.save(parent);
    }

    @Override
    public boolean validateSplitConditions(WorkOrder workOrder, WorkOrderSplitRule splitRule) {
        return WorkOrderPartition.conditionsMatch(workOrder, splitRule);
    }

}