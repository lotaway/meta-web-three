package com.metawebthree.inventoryalert.interfaces.admin;

import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.common.enums.ResponseStatus;
import com.metawebthree.inventoryalert.application.dto.InventoryAlertDTO;
import com.metawebthree.inventoryalert.application.service.InventoryAlertApplicationService;
import com.metawebthree.inventoryalert.domain.model.AlertLevel;
import com.metawebthree.inventoryalert.domain.model.AlertStatus;
import com.metawebthree.inventoryalert.domain.model.InventoryAlertDO;
import com.metawebthree.inventoryalert.domain.repository.InventoryAlertRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@RestController
@RequestMapping("/api/admin/inventory-alert")
public class InventoryAlertAdminController {

    @Autowired
    private InventoryAlertApplicationService alertService;

    @Autowired
    private InventoryAlertRepository alertRepository;

    @GetMapping("/list")
    public ApiResponse<Map<String, Object>> listAlerts(
            @RequestParam(defaultValue = "1") Integer pageNum,
            @RequestParam(defaultValue = "10") Integer pageSize,
            @RequestParam(required = false) Long productId,
            @RequestParam(required = false) String productName,
            @RequestParam(required = false) Integer alertStatus,
            @RequestParam(required = false) Integer alertLevel) {
        int safePageNum = Math.max(pageNum == null ? 1 : pageNum, 1);
        int safePageSize = Math.min(Math.max(pageSize == null ? 10 : pageSize, 1), 100);
        long offset = (long) (safePageNum - 1) * safePageSize;
        List<InventoryAlertDO> page = alertRepository.findPage(offset, safePageSize, productId, productName, alertStatus, alertLevel);
        long total = alertRepository.count(productId, productName, alertStatus, alertLevel);
        List<InventoryAlertDTO> pageData = page.stream()
                .map(this::convertToDTO)
                .collect(Collectors.toList());
        Map<String, Object> result = new HashMap<>();
        result.put("list", pageData);
        result.put("total", total);
        result.put("pageNum", safePageNum);
        result.put("pageSize", safePageSize);
        return ApiResponse.success(result);
    }

    @GetMapping("/{id}")
    public ApiResponse<InventoryAlertDTO> getAlertById(@PathVariable Long id) {
        InventoryAlertDO alert = alertRepository.findById(id);
        if (alert == null) {
            return ApiResponse.error(ResponseStatus.NOT_FOUND, "Alert not found");
        }
        return ApiResponse.success(convertToDTO(alert));
    }

    @PostMapping("/resolve")
    public ApiResponse<InventoryAlertDTO> resolveAlert(@RequestParam Long id, @RequestParam(required = false) String remark) {
        try {
            InventoryAlertDTO result = alertService.processAlert(id, true, remark);
            return ApiResponse.success(result);
        } catch (Exception e) {
            return ApiResponse.error(ResponseStatus.NOT_FOUND, e.getMessage());
        }
    }

    @PostMapping("/ignore")
    public ApiResponse<InventoryAlertDTO> ignoreAlert(@RequestParam Long id, @RequestParam(required = false) String remark) {
        try {
            InventoryAlertDTO result = alertService.processAlert(id, false, remark);
            return ApiResponse.success(result);
        } catch (Exception e) {
            return ApiResponse.error(ResponseStatus.NOT_FOUND, e.getMessage());
        }
    }

    @GetMapping("/statistics")
    public ApiResponse<Map<String, Object>> getStatistics() {
        List<InventoryAlertDO> allAlerts = alertRepository.findAll();

        long total = allAlerts.size();
        long pending = allAlerts.stream()
                .filter(a -> a.getAlertStatus() != null && a.getAlertStatus().equals(AlertStatus.PENDING.getCode()))
                .count();
        long highPriority = allAlerts.stream()
                .filter(a -> a.getAlertLevel() != null && a.getAlertLevel() >= AlertLevel.HIGH.getCode())
                .filter(a -> a.getAlertStatus() != null && a.getAlertStatus() <= AlertStatus.NOTIFIED.getCode())
                .count();
        long resolved = allAlerts.stream()
                .filter(a -> a.getAlertStatus() != null && a.getAlertStatus().equals(AlertStatus.RESOLVED.getCode()))
                .count();

        Map<String, Object> stats = new HashMap<>();
        stats.put("total", total);
        stats.put("pending", pending);
        stats.put("highPriority", highPriority);
        stats.put("resolved", resolved);
        stats.put("ignored", allAlerts.stream()
                .filter(a -> a.getAlertStatus() != null && a.getAlertStatus().equals(AlertStatus.IGNORED.getCode()))
                .count());

        return ApiResponse.success(stats);
    }

    @GetMapping("/high-priority")
    public ApiResponse<List<InventoryAlertDTO>> getHighPriorityAlerts() {
        List<InventoryAlertDTO> result = alertService.getHighPriorityAlerts();
        return ApiResponse.success(result);
    }

    private InventoryAlertDTO convertToDTO(InventoryAlertDO alert) {
        InventoryAlertDTO dto = new InventoryAlertDTO();
        dto.setId(alert.getId());
        dto.setProductId(alert.getProductId());
        dto.setSkuId(alert.getSkuId());
        dto.setProductName(alert.getProductName());
        dto.setSkuCode(alert.getSkuCode());
        dto.setWarehouseId(alert.getWarehouseId());
        dto.setWarehouseName(alert.getWarehouseName());
        dto.setCurrentStock(alert.getCurrentStock());
        dto.setThreshold(alert.getThreshold());
        dto.setAlertLevel(alert.getAlertLevel());
        dto.setAlertStatus(alert.getAlertStatus());
        dto.setAlertMessage(alert.getAlertMessage());
        dto.setRemark(alert.getRemark());

        if (alert.getAlertLevel() != null) {
            for (AlertLevel level : AlertLevel.values()) {
                if (level.getCode().equals(alert.getAlertLevel())) {
                    dto.setAlertLevelDesc(level.getDesc());
                    break;
                }
            }
        }

        if (alert.getAlertStatus() != null) {
            for (AlertStatus status : AlertStatus.values()) {
                if (status.getCode().equals(alert.getAlertStatus())) {
                    dto.setAlertStatusDesc(status.getDesc());
                    break;
                }
            }
        }

        if (alert.getAlertTime() != null) {
            dto.setAlertTime(alert.getAlertTime().toString());
        }
        if (alert.getResolvedTime() != null) {
            dto.setResolvedTime(alert.getResolvedTime().toString());
        }

        return dto;
    }
}