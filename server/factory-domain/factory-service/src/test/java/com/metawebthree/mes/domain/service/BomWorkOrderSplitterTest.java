package com.metawebthree.mes.domain.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.metawebthree.mes.domain.entity.BomBillOfMaterials;
import com.metawebthree.mes.domain.entity.BomItem;
import com.metawebthree.mes.domain.entity.MaterialRequirement;
import com.metawebthree.mes.domain.entity.ProcessRoute;
import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.WorkOrderSplitRule;
import com.metawebthree.mes.domain.repository.BomRepository;
import com.metawebthree.mes.domain.repository.MaterialRequirementRepository;
import com.metawebthree.mes.domain.repository.ProcessRouteRepository;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import java.math.BigDecimal;
import java.math.MathContext;
import java.time.LocalDateTime;
import java.util.List;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;

class BomWorkOrderSplitterTest {

    @Test
    void split_shouldCreateRootMaterialRequirementAndPersistBomSnapshot() {
        WorkOrderRepository orders = org.mockito.Mockito.mock(WorkOrderRepository.class);
        BomRepository boms = org.mockito.Mockito.mock(BomRepository.class);
        MaterialRequirementRepository requirements = org.mockito.Mockito.mock(MaterialRequirementRepository.class);
        ProcessRouteRepository routes = org.mockito.Mockito.mock(ProcessRouteRepository.class);
        WorkOrder parent = parent();
        BomBillOfMaterials bom = bom();
        BomItem material = new BomItem();
        material.create(10L, "M-1", "Material", 2.0, "EA", "Each");
        material.applyScrapRate(0.1);
        bom.addItem(material);
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of());
        when(boms.findById(10L)).thenReturn(Optional.of(bom));
        when(boms.findByProductCode("P-1")).thenReturn(List.of(bom));
        when(requirements.findByWorkOrderNo("WO-100")).thenReturn(Optional.empty());

        List<WorkOrder> children = new BomWorkOrderSplitter(boms, orders, requirements, routes)
                .split(parent, rule());

        assertEquals(0, children.size());
        assertEquals(WorkOrder.WorkOrderStatus.CANCELLED, parent.getStatus());
        assertEquals(10L, parent.getBomId());
        assertEquals("V1", parent.getBomVersion());
        ArgumentCaptor<MaterialRequirement> captor = ArgumentCaptor.forClass(MaterialRequirement.class);
        verify(requirements).save(captor.capture());
        MaterialRequirement requirement = captor.getValue();
        assertEquals("WO-100", requirement.getWorkOrderNo());
        assertEquals(10L, requirement.getBomId());
        assertEquals("V1", requirement.getBomVersion());
        BigDecimal expected = BigDecimal.valueOf(20).divide(BigDecimal.valueOf(0.9), MathContext.DECIMAL128);
        assertEquals(0, expected.compareTo(requirement.getItems().get(0).getRequiredQuantity()));
        verify(orders).save(parent);
    }

    @Test
    void split_shouldRejectOverlappingEffectiveMainBomsBeforeWriting() {
        WorkOrderRepository orders = org.mockito.Mockito.mock(WorkOrderRepository.class);
        BomRepository boms = org.mockito.Mockito.mock(BomRepository.class);
        MaterialRequirementRepository requirements = org.mockito.Mockito.mock(MaterialRequirementRepository.class);
        ProcessRouteRepository routes = org.mockito.Mockito.mock(ProcessRouteRepository.class);
        WorkOrder parent = parent();
        BomBillOfMaterials selected = bom();
        BomBillOfMaterials overlapping = bom();
        overlapping.setId(11L);
        overlapping.setVersion("V2");
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of());
        when(boms.findById(10L)).thenReturn(Optional.of(selected));
        when(boms.findByProductCode("P-1")).thenReturn(List.of(selected, overlapping));
        when(requirements.findByWorkOrderNo("WO-100")).thenReturn(Optional.empty());

        assertThrows(IllegalStateException.class,
                () -> new BomWorkOrderSplitter(boms, orders, requirements, routes).split(parent, rule()));

        verify(requirements, never()).save(any());
        verify(orders, never()).save(any());
    }


    @Test
    void split_shouldCreateRecursiveSubassemblyWorkOrderAndOwnMaterialRequirement() {
        WorkOrderRepository orders = org.mockito.Mockito.mock(WorkOrderRepository.class);
        BomRepository boms = org.mockito.Mockito.mock(BomRepository.class);
        MaterialRequirementRepository requirements = org.mockito.Mockito.mock(MaterialRequirementRepository.class);
        ProcessRouteRepository routes = org.mockito.Mockito.mock(ProcessRouteRepository.class);
        WorkOrder parent = parent();
        BomBillOfMaterials bom = bom();
        BomItem subassembly = new BomItem();
        subassembly.createSubassembly(10L, "SUB-1", "Subassembly", 2.0, "EA", "Each", null, 1);
        BomItem material = new BomItem();
        material.createComponent(10L, "M-2", "Component", 3.0, "EA", "Each", "SUB-1");
        bom.addItem(subassembly);
        bom.addItem(material);
        ProcessRoute route = new ProcessRoute();
        route.create("ROUTE-SUB", "Subassembly route", "SUB-1");
        route.setId(20L);
        route.activate();
        route.setEffectiveDate(LocalDateTime.now().minusDays(1));
        route.setExpiryDate(LocalDateTime.now().plusDays(1));
        ProcessRoute.ProcessStep step = new ProcessRoute.ProcessStep();
        step.setStepNo(1);
        step.setProcessCode("ASSEMBLE");
        route.setSteps(List.of(step));
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of());
        when(orders.findByWorkOrderNo("WO-100-B001")).thenReturn(Optional.empty());
        when(boms.findById(10L)).thenReturn(Optional.of(bom));
        when(boms.findByProductCode("P-1")).thenReturn(List.of(bom));
        when(requirements.findByWorkOrderNo("WO-100")).thenReturn(Optional.empty());
        when(routes.findByProductCode("SUB-1")).thenReturn(List.of(route));

        List<WorkOrder> children = new BomWorkOrderSplitter(boms, orders, requirements, routes)
                .split(parent, rule());

        assertEquals(1, children.size());
        WorkOrder child = children.get(0);
        assertEquals("SUB-1", child.getProductCode());
        assertEquals(20, child.getQuantity());
        assertEquals(1L, child.getParentWorkOrderId());
        assertEquals("BY_BOM", child.getSplitType());
        assertEquals(1, child.getProcessRouteVersion());
        ArgumentCaptor<MaterialRequirement> captor = ArgumentCaptor.forClass(MaterialRequirement.class);
        verify(requirements).save(captor.capture());
        MaterialRequirement requirement = captor.getValue();
        assertEquals(child.getWorkOrderNo(), requirement.getWorkOrderNo());
        assertEquals("M-2", requirement.getItems().get(0).getMaterialCode());
        assertEquals(BigDecimal.valueOf(60), requirement.getItems().get(0).getRequiredQuantity());
    }

    @Test
    void split_shouldRejectSubassemblyWithoutExactlyOneEffectiveRoute() {
        WorkOrderRepository orders = org.mockito.Mockito.mock(WorkOrderRepository.class);
        BomRepository boms = org.mockito.Mockito.mock(BomRepository.class);
        MaterialRequirementRepository requirements = org.mockito.Mockito.mock(MaterialRequirementRepository.class);
        ProcessRouteRepository routes = org.mockito.Mockito.mock(ProcessRouteRepository.class);
        WorkOrder parent = parent();
        BomBillOfMaterials bom = bom();
        BomItem subassembly = new BomItem();
        subassembly.createSubassembly(10L, "SUB-1", "Subassembly", 2.0, "EA", "Each", null, 1);
        bom.addItem(subassembly);
        ProcessRoute route = new ProcessRoute();
        route.create("ROUTE-SUB", "Subassembly route", "SUB-1");
        route.setId(20L);
        route.activate();
        route.setEffectiveDate(LocalDateTime.now().minusDays(1));
        route.setExpiryDate(LocalDateTime.now().plusDays(1));
        ProcessRoute.ProcessStep step = new ProcessRoute.ProcessStep();
        step.setStepNo(1);
        step.setProcessCode("ASSEMBLE");
        route.setSteps(List.of(step));
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of());
        when(boms.findById(10L)).thenReturn(Optional.of(bom));
        when(boms.findByProductCode("P-1")).thenReturn(List.of(bom));
        when(requirements.findByWorkOrderNo("WO-100")).thenReturn(Optional.empty());
        when(routes.findByProductCode("SUB-1")).thenReturn(List.of(route, route));

        assertThrows(IllegalStateException.class,
                () -> new BomWorkOrderSplitter(boms, orders, requirements, routes).split(parent, rule()));

        verify(orders, never()).save(any());
        verify(requirements, never()).save(any());
    }


    @Test
    void split_shouldRejectInactiveBomVersionBeforeWriting() {
        WorkOrderRepository orders = org.mockito.Mockito.mock(WorkOrderRepository.class);
        BomRepository boms = org.mockito.Mockito.mock(BomRepository.class);
        MaterialRequirementRepository requirements = org.mockito.Mockito.mock(MaterialRequirementRepository.class);
        ProcessRouteRepository routes = org.mockito.Mockito.mock(ProcessRouteRepository.class);
        WorkOrder parent = parent();
        BomBillOfMaterials bom = bom();
        bom.setVersionStatus("DRAFT");
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of());
        when(boms.findById(10L)).thenReturn(Optional.of(bom));
        when(boms.findByProductCode("P-1")).thenReturn(List.of(bom));
        when(requirements.findByWorkOrderNo("WO-100")).thenReturn(Optional.empty());

        assertThrows(IllegalStateException.class,
                () -> new BomWorkOrderSplitter(boms, orders, requirements, routes).split(parent, rule()));

        verify(orders, never()).save(any());
        verify(requirements, never()).save(any());
    }

    @Test
    void split_shouldRejectInvalidScrapRateBeforeWriting() {
        WorkOrderRepository orders = org.mockito.Mockito.mock(WorkOrderRepository.class);
        BomRepository boms = org.mockito.Mockito.mock(BomRepository.class);
        MaterialRequirementRepository requirements = org.mockito.Mockito.mock(MaterialRequirementRepository.class);
        ProcessRouteRepository routes = org.mockito.Mockito.mock(ProcessRouteRepository.class);
        WorkOrder parent = parent();
        BomBillOfMaterials bom = bom();
        BomItem material = new BomItem();
        material.create(10L, "M-1", "Material", 2.0, "EA", "Each");
        material.setScrapRate(1.0);
        bom.addItem(material);
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of());
        when(boms.findById(10L)).thenReturn(Optional.of(bom));
        when(boms.findByProductCode("P-1")).thenReturn(List.of(bom));
        when(requirements.findByWorkOrderNo("WO-100")).thenReturn(Optional.empty());

        assertThrows(IllegalStateException.class,
                () -> new BomWorkOrderSplitter(boms, orders, requirements, routes).split(parent, rule()));

        verify(orders, never()).save(any());
        verify(requirements, never()).save(any());
    }


    @Test
    void split_shouldRejectExistingChildrenWithoutChangingParent() {
        WorkOrderRepository orders = org.mockito.Mockito.mock(WorkOrderRepository.class);
        BomRepository boms = org.mockito.Mockito.mock(BomRepository.class);
        MaterialRequirementRepository requirements = org.mockito.Mockito.mock(MaterialRequirementRepository.class);
        ProcessRouteRepository routes = org.mockito.Mockito.mock(ProcessRouteRepository.class);
        WorkOrder parent = parent();
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of(parent()));

        assertThrows(IllegalStateException.class,
                () -> new BomWorkOrderSplitter(boms, orders, requirements, routes).split(parent, rule()));

        assertEquals(WorkOrder.WorkOrderStatus.DRAFT, parent.getStatus());
        verify(boms, never()).findById(any());
        verify(orders, never()).save(any());
        verify(requirements, never()).save(any());
    }


    @Test
    void split_shouldRejectSubassemblyRouteWithoutPositiveVersion() {
        WorkOrderRepository orders = org.mockito.Mockito.mock(WorkOrderRepository.class);
        BomRepository boms = org.mockito.Mockito.mock(BomRepository.class);
        MaterialRequirementRepository requirements = org.mockito.Mockito.mock(MaterialRequirementRepository.class);
        ProcessRouteRepository routes = org.mockito.Mockito.mock(ProcessRouteRepository.class);
        WorkOrder parent = parent();
        BomBillOfMaterials bom = bom();
        BomItem subassembly = new BomItem();
        subassembly.createSubassembly(10L, "SUB-1", "Subassembly", 2.0, "EA", "Each", null, 1);
        bom.addItem(subassembly);
        ProcessRoute route = new ProcessRoute();
        route.create("ROUTE-SUB", "Subassembly route", "SUB-1");
        route.setId(20L);
        route.setVersion(0);
        route.activate();
        ProcessRoute.ProcessStep step = new ProcessRoute.ProcessStep();
        step.setStepNo(1);
        step.setProcessCode("ASSEMBLE");
        route.setSteps(List.of(step));
        when(orders.findByIdForUpdate(1L)).thenReturn(Optional.of(parent));
        when(orders.findByParentWorkOrderId(1L)).thenReturn(List.of());
        when(boms.findById(10L)).thenReturn(Optional.of(bom));
        when(boms.findByProductCode("P-1")).thenReturn(List.of(bom));
        when(requirements.findByWorkOrderNo("WO-100")).thenReturn(Optional.empty());
        when(routes.findByProductCode("SUB-1")).thenReturn(List.of(route));

        assertThrows(IllegalStateException.class,
                () -> new BomWorkOrderSplitter(boms, orders, requirements, routes).split(parent, rule()));

        verify(orders, never()).save(any());
        verify(requirements, never()).save(any());
    }

    private WorkOrder parent() {
        WorkOrder parent = new WorkOrder();
        parent.createWithType("WO-100", "P-1", "Product", 10, "W-1", "R-1", "STANDARD");
        parent.setId(1L);
        return parent;
    }

    private BomBillOfMaterials bom() {
        BomBillOfMaterials bom = new BomBillOfMaterials();
        bom.create("BOM-P-1", "P-1", "Product", "V1", "MAIN");
        bom.setId(10L);
        bom.activate();
        bom.setEffectiveDate(LocalDateTime.now().minusDays(1));
        return bom;
    }

    private WorkOrderSplitRule rule() {
        WorkOrderSplitRule rule = new WorkOrderSplitRule();
        rule.create("BOM split", "BOM", "BY_BOM");
        rule.setId(2L);
        rule.setBomId("10");
        return rule;
    }
}
