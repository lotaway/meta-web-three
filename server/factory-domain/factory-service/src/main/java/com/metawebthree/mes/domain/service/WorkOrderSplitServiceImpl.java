package com.metawebthree.mes.domain.service;

import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.WorkOrderSplitRule;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import com.metawebthree.mes.domain.repository.WorkOrderSplitRuleRepository;

import java.util.List;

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
        return new WorkOrderPartition(workOrderRepository, splitRuleRepository)
                .execute(parentWorkOrder, splitRuleId, null);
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
        throw new UnsupportedOperationException(
                "Merge/aggregation semantics are not yet implemented. "
                + "Parent/child execution and completion aggregation rules must be "
                + "defined first. See TODO.md for planned implementation.");
    }

    @Override
    public boolean validateSplitConditions(WorkOrder workOrder, WorkOrderSplitRule splitRule) {
        return WorkOrderPartition.conditionsMatch(workOrder, splitRule);
    }

}