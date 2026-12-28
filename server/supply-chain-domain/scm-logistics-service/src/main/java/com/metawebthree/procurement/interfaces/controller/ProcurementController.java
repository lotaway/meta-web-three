package com.metawebthree.procurement.interfaces.controller;

import com.metawebthree.common.annotations.RequirePermission;
import com.metawebthree.common.SupplyChainPermissions;
import com.metawebthree.procurement.application.ProcurementApplicationService;
import com.metawebthree.procurement.application.dto.ProcurementOrderDTO;
import com.metawebthree.procurement.application.dto.ProcurementOrderPageDTO;
import org.springframework.web.bind.annotation.*;

/**
 * 采购管理 REST API
 * 能力: 采购订单、供应商管理(关联)、采购入库
 */
@RestController
@RequestMapping("/api/procurement")
public class ProcurementController {

    private final ProcurementApplicationService procurementService;

    public ProcurementController(ProcurementApplicationService procurementService) {
        this.procurementService = procurementService;
    }

    @PostMapping("/orders")
    @RequirePermission(SupplyChainPermissions.PROCUREMENT_CREATE)
    public ProcurementOrderDTO createOrder(@RequestBody ProcurementOrderDTO dto) {
        return procurementService.createOrder(dto);
    }

    @GetMapping("/orders/{orderNo}")
    @RequirePermission(SupplyChainPermissions.PROCUREMENT_READ)
    public ProcurementOrderDTO queryOrder(@PathVariable String orderNo) {
        return procurementService.queryOrder(orderNo);
    }

    @PostMapping("/orders/{orderNo}/approve")
    @RequirePermission(SupplyChainPermissions.PROCUREMENT_APPROVE)
    public ProcurementOrderDTO approveOrder(
            @PathVariable String orderNo,
            @RequestHeader("X-User-Id") Long approverId) {
        return procurementService.approveOrder(orderNo, String.valueOf(approverId));
    }

    @PostMapping("/orders/{orderNo}/reject")
    @RequirePermission(SupplyChainPermissions.PROCUREMENT_REJECT)
    public ProcurementOrderDTO rejectOrder(
            @PathVariable String orderNo,
            @RequestParam String reason) {
        return procurementService.rejectOrder(orderNo, reason);
    }

    @GetMapping("/orders")
    @RequirePermission(SupplyChainPermissions.PROCUREMENT_READ)
    public ProcurementOrderPageDTO listOrders(
            @RequestParam(defaultValue = "1") int pageNum,
            @RequestParam(defaultValue = "10") int pageSize,
            @RequestParam(required = false) String status,
            @RequestParam(required = false) String orderNo,
            @RequestParam(required = false) String supplierCode) {
        int safePageNum = Math.max(pageNum, 1);
        int safePageSize = Math.min(Math.max(pageSize, 1), 100);
        return procurementService.pageOrders(safePageNum, safePageSize, status, orderNo, supplierCode);
    }
}