package com.metawebthree.mes.domain.service;

import com.metawebthree.mes.domain.entity.ProcessRoute;
import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.WorkOrderSplitRule;
import com.metawebthree.mes.domain.repository.ProcessRouteRepository;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import com.metawebthree.mes.domain.repository.WorkOrderSplitRuleRepository;
import org.junit.jupiter.api.Test;

import java.time.LocalDateTime;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.Mockito.*;

class WorkOrderSplitTest {
    private WorkOrder parent() {
        WorkOrder workOrder = new WorkOrder();
        workOrder.createWithType("WO-100", "P", "Product", 100, "W", "R", "SPECIAL");
        workOrder.setId(1L);
        return workOrder;
    }

    private WorkOrderSplitRule rule(String type) {
        WorkOrderSplitRule rule = new WorkOrderSplitRule();
        rule.create("Split", "S", type);
        rule.setId(2L);
        rule.setSplitQuantity(30);
        return rule;
    }

    private ProcessRoute processRoute() {
        ProcessRoute route = new ProcessRoute();
        route.create("R", "Route", "P");
        route.setId(5L);
        route.activate();
        route.setEffectiveDate(LocalDateTime.now().minusDays(1));
        route.setExpiryDate(LocalDateTime.now().plusDays(1));

        ProcessRoute.ProcessStep cutting = new ProcessRoute.ProcessStep();
        cutting.setStepNo(1);
        cutting.setProcessCode("CUT");
        cutting.setProcessName("Cutting");
        cutting.setWorkstationId(11L);
        cutting.setStandardTime(15);
        cutting.setQualityCheckpoint("CUT_CHECK");
        cutting.setSuccessorStepNo(2);

        ProcessRoute.ProcessStep assembly = new ProcessRoute.ProcessStep();
        assembly.setStepNo(2);
        assembly.setProcessCode("ASSEMBLY");
        assembly.setProcessName("Assembly");
        assembly.setWorkstationId(12L);
        assembly.setStandardTime(25);
        assembly.setQualityCheckpoint("ASSEMBLY_CHECK");
        assembly.setPredecessorStepNo(1);

        route.setSteps(List.of(cutting, assembly));
        return route;
    }

    private WorkOrderSplitServiceImpl service(
            WorkOrderSplitRuleRepository rules,
            WorkOrderRepository orders,
            ProcessRouteRepository routes) {
        return new WorkOrderSplitServiceImpl(rules, orders, routes);
    }

    @Test
    void batchUsesStoredStateAndConservesQuantity() {
        WorkOrderRepository orders = mock(WorkOrderRepository.class);
        WorkOrderSplitRuleRepository rules = mock(WorkOrderSplitRuleRepository.class);
        WorkOrder saved = parent();
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(saved));
        when(rules.findById(2L)).thenReturn(Optional.of(rule("BY_QUANTITY")));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of());

        WorkOrder untrusted = parent();
        untrusted.setQuantity(1);
        List<WorkOrder> children = service(rules, orders, mock(ProcessRouteRepository.class))
                .splitWorkOrder(untrusted, 2L);

        assertEquals(List.of(30, 30, 30, 10), children.stream().map(WorkOrder::getQuantity).toList());
        assertEquals(100, saved.getQuantity());
        assertEquals(WorkOrder.WorkOrderStatus.CANCELLED, saved.getStatus());
        assertEquals("BY_QUANTITY", saved.getSplitType());
        assertTrue(children.stream().allMatch(child ->
                "SPECIAL".equals(child.getTypeCode()) && child.getParentWorkOrderId() == 1L));
        verify(orders, times(5)).save(any());
    }

    @Test
    void manualPreservesMetadata() {
        List<WorkOrder> children = WorkOrderPartition.preview(parent(), rule("MANUAL"), List.of(25, 75));
        assertEquals("WO-100-S01", children.get(0).getWorkOrderNo());
        assertEquals("R", children.get(0).getProcessRouteId());
        assertEquals(100, children.stream().mapToInt(WorkOrder::getQuantity).sum());
    }

    @Test
    void invalidQuantitiesAndOverflowReject() {
        for (List<Integer> values : List.of(
                List.of(0, 100),
                List.of(-1, 101),
                List.of(40, 50),
                List.of(Integer.MAX_VALUE, Integer.MAX_VALUE),
                List.of(100))) {
            assertThrows(IllegalArgumentException.class,
                    () -> WorkOrderPartition.preview(parent(), rule("MANUAL"), values));
        }
        assertThrows(IllegalArgumentException.class,
                () -> WorkOrderPartition.preview(parent(), rule("MANUAL"), Arrays.asList(null, 100)));
        assertThrows(IllegalArgumentException.class,
                () -> WorkOrderPartition.preview(parent(), rule("MANUAL"), null));
    }

    @Test
    void processSplitSnapshotsEachRouteStep() {
        WorkOrderRepository orders = mock(WorkOrderRepository.class);
        WorkOrderSplitRuleRepository rules = mock(WorkOrderSplitRuleRepository.class);
        ProcessRouteRepository routes = mock(ProcessRouteRepository.class);
        WorkOrder savedParent = parent();
        WorkOrderSplitRule splitRule = rule("BY_PROCESS");
        splitRule.setProcessRouteId("R");

        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(savedParent));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of());
        when(rules.findById(2L)).thenReturn(Optional.of(splitRule));
        when(routes.findByRouteCode("R")).thenReturn(Optional.of(processRoute()));

        List<WorkOrder> children = service(rules, orders, routes).splitWorkOrder(parent(), 2L);

        assertEquals(2, children.size());
        assertEquals(List.of("CUT", "ASSEMBLY"), children.stream().map(WorkOrder::getProcessCode).toList());
        assertTrue(children.stream().allMatch(child -> child.getQuantity() == 100));
        assertTrue(children.stream().allMatch(child -> child.getProcessRouteVersion() == 1));
        assertTrue(children.stream().allMatch(child -> child.getProcessStepCount() == 2));
        assertEquals(15, children.get(0).getProcessStandardTime());
        assertEquals("CUT_CHECK", children.get(0).getProcessQualityCheckpoint());
        assertEquals(11L, children.get(0).getProcessWorkstationId());
        assertEquals(WorkOrder.WorkOrderStatus.CANCELLED, savedParent.getStatus());
        assertEquals("BY_PROCESS", savedParent.getSplitType());
        assertEquals(2, savedParent.getProcessStepCount());
        verify(orders, times(3)).save(any());
    }

    @Test
    void processMergeUsesTheBottleneckCompletedQuantity() {
        WorkOrderRepository orders = mock(WorkOrderRepository.class);
        WorkOrderSplitRuleRepository rules = mock(WorkOrderSplitRuleRepository.class);
        ProcessRouteRepository routes = mock(ProcessRouteRepository.class);
        WorkOrder parent = parent();
        parent.setStatus(WorkOrder.WorkOrderStatus.CANCELLED);
        parent.setSplitRuleId(2L);
        parent.setSplitSequence(0);
        parent.setSplitType("BY_PROCESS");
        parent.setProcessRouteVersion(1);
        parent.setProcessStepCount(2);

        WorkOrder cutting = processChild("CUT", 1, 80);
        WorkOrder assembly = processChild("ASSEMBLY", 2, 75);
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of(cutting, assembly));
        when(orders.save(any())).thenAnswer(invocation -> invocation.getArgument(0));

        WorkOrder merged = service(rules, orders, routes).mergeChildWorkOrders(1L);

        assertEquals(75, merged.getCompletedQuantity());
        assertEquals(WorkOrder.WorkOrderStatus.COMPLETED, merged.getStatus());
        verify(orders).save(parent);
    }

    private WorkOrder processChild(String processCode, int sequence, int completedQuantity) {
        WorkOrder child = new WorkOrder();
        child.createWithType("WO-100-P0" + sequence, "P", "Product", 100, "W", "R", "SPECIAL");
        child.setId((long) sequence + 10);
        child.setParentWorkOrderId(1L);
        child.setSplitRuleId(2L);
        child.setSplitSequence(sequence);
        child.setSplitType("BY_PROCESS");
        child.setProcessCode(processCode);
        child.setProcessStepNo(sequence);
        child.setProcessStepCount(2);
        child.setProcessRouteVersion(1);
        child.setStatus(WorkOrder.WorkOrderStatus.COMPLETED);
        child.setCompletedQuantity(completedQuantity);
        return child;
    }

    @Test
    void bomSplitRemainsExplicitlyUnsupportedAndEmptyMergeRejects() {
        WorkOrderRepository orders = mock(WorkOrderRepository.class);
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent()));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of());
        WorkOrderSplitServiceImpl service = service(
                mock(WorkOrderSplitRuleRepository.class),
                orders,
                mock(ProcessRouteRepository.class));
        assertThrows(UnsupportedOperationException.class,
                () -> service.splitByBom(parent(), rule("BY_BOM")));
        assertThrows(IllegalStateException.class, () -> service.mergeChildWorkOrders(1L));
    }

    @Test
    void disabledNonDraftAndCountReject() {
        WorkOrderSplitRule disabled = rule("MANUAL");
        disabled.disable();
        assertThrows(IllegalArgumentException.class,
                () -> WorkOrderPartition.preview(parent(), disabled, List.of(50, 50)));

        WorkOrder released = parent();
        released.setStatus(WorkOrder.WorkOrderStatus.RELEASED);
        assertThrows(IllegalStateException.class,
                () -> WorkOrderPartition.preview(released, rule("MANUAL"), List.of(50, 50)));

        WorkOrderSplitRule limited = rule("MANUAL");
        limited.setMaxChildOrders(2);
        assertThrows(IllegalArgumentException.class,
                () -> WorkOrderPartition.preview(parent(), limited, List.of(30, 30, 40)));
    }

    @Test
    void numericConditionsAndUnsupportedLogic() {
        WorkOrderSplitRule splitRule = rule("MANUAL");
        WorkOrderSplitRule.SplitCondition condition = new WorkOrderSplitRule.SplitCondition();
        condition.setField("quantity");
        condition.setOperator("EQ");
        condition.setValue(100L);
        splitRule.setConditions(List.of(condition));
        assertTrue(WorkOrderPartition.conditionsMatch(parent(), splitRule));

        condition.setOperator("GTE");
        condition.setValue(null);
        assertFalse(WorkOrderPartition.conditionsMatch(parent(), splitRule));
        condition.setLogic("OR");
        assertThrows(IllegalArgumentException.class,
                () -> WorkOrderPartition.conditionsMatch(parent(), splitRule));
    }

    @Test
    void previousChildrenRejectWithoutWrites() {
        WorkOrderRepository orders = mock(WorkOrderRepository.class);
        WorkOrderSplitRuleRepository rules = mock(WorkOrderSplitRuleRepository.class);
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent()));
        when(rules.findById(2L)).thenReturn(Optional.of(rule("BY_QUANTITY")));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of(parent()));

        assertThrows(IllegalStateException.class,
                () -> service(rules, orders, mock(ProcessRouteRepository.class)).splitWorkOrder(parent(), 2L));
        verify(orders, never()).save(any());
    }
}
