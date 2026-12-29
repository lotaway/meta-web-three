package com.metawebthree.mes.domain.service;

import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.WorkOrderSplitRule;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import com.metawebthree.mes.domain.repository.WorkOrderSplitRuleRepository;

import java.util.List;
import java.util.Objects;

import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

@Service
@Transactional
public class WorkOrderSplitServiceImpl implements WorkOrderSplitService {

    private final WorkOrderSplitRuleRepository splitRuleRepository;
    private final WorkOrderRepository workOrderRepository;

    public WorkOrderSplitServiceImpl(
            WorkOrderSplitRuleRepository splitRuleRepository,
            WorkOrderRepository workOrderRepository) {
        this.splitRuleRepository = splitRuleRepository;
        this.workOrderRepository = workOrderRepository;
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
        throw new UnsupportedOperationException(
                "BY_PROCESS split strategy is not yet implemented. "
                + "Requires routing task decomposition, operation sequencing and "
                + "parent/child completion aggregation. "
                + "See TODO.md for planned implementation.");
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
        if (!"BY_QUANTITY".equals(splitType) && !"MANUAL".equals(splitType)) {
            throw new UnsupportedOperationException("Merge is not implemented for split type: " + splitType);
        }
        long completedQuantity = 0;
        java.time.LocalDateTime actualStart = null;
        java.time.LocalDateTime actualEnd = null;
        for (WorkOrder child : children) {
            if (!Objects.equals(parentWorkOrderId, child.getParentWorkOrderId())) {
                throw new IllegalStateException("Child work order has an invalid parent reference");
            }
            if (!Objects.equals(splitType, child.getSplitType())) {
                throw new IllegalStateException("Parent contains mixed split strategies");
            }
            if (child.getStatus() != WorkOrder.WorkOrderStatus.COMPLETED) {
                throw new IllegalStateException("All child work orders must be COMPLETED before merge");
            }
            completedQuantity += child.getCompletedQuantity() == null ? 0 : child.getCompletedQuantity();
            if (child.getActualStartTime() != null
                    && (actualStart == null || child.getActualStartTime().isBefore(actualStart))) {
                actualStart = child.getActualStartTime();
            }
            if (child.getActualEndTime() != null
                    && (actualEnd == null || child.getActualEndTime().isAfter(actualEnd))) {
                actualEnd = child.getActualEndTime();
            }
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