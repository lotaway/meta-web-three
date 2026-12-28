package com.metawebthree.order.interfaces.web;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.order.application.OrderReturnApplicationService;
import com.metawebthree.order.domain.model.OrderReturnApply;
import com.metawebthree.order.domain.model.ReturnApplyDO;
import com.metawebthree.order.infrastructure.persistence.mapper.ReturnApplyMapper;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import lombok.RequiredArgsConstructor;
import org.springframework.validation.annotation.Validated;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.web.bind.annotation.*;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@Validated
@RestController
@RequestMapping("/returnApply")
@RequiredArgsConstructor
@Tag(name = "Order Return Management")
public class OrderReturnController {

    private final OrderReturnApplicationService returnService;
    private final ReturnApplyMapper returnApplyMapper;

    @Operation(summary = "Submit return application")
    @PostMapping
    public ApiResponse<Void> apply(@RequestBody OrderReturnApply apply) {
        returnService.applyReturn(apply);
        return ApiResponse.success();
    }

    @Operation(summary = "Get return application by id")
    @GetMapping("/{id}")
    public ApiResponse<OrderReturnApply> details(@PathVariable Long id) {
        return ApiResponse.success(returnService.getReturn(id));
    }

    @Operation(summary = "Update return application status")
    @PutMapping("/{id}")
    public ApiResponse<Void> handle(@PathVariable Long id, @RequestBody OrderReturnApply apply) {
        returnService.handleReturn(apply);
        return ApiResponse.success();
    }

    @Operation(summary = "List return applications by order Sn")
    @GetMapping("/order/{orderSn}")
    public ApiResponse<List<OrderReturnApply>> listByOrder(@PathVariable String orderSn) {
        return ApiResponse.success(returnService.listByOrder(orderSn));
    }

    @Operation(summary = "Remove application history")
    @DeleteMapping("/{id}")
    public ApiResponse<Void> remove(@PathVariable Long id) {
        returnService.removeHistory(id);
        return ApiResponse.success();
    }

    // === Admin endpoints ===

    @Operation(summary = "分页查询退货申请")
    @GetMapping("/list")
    public ApiResponse<Page<ReturnApplyDO>> list(
            @RequestParam(defaultValue = "1") Integer pageNum,
            @RequestParam(defaultValue = "10") Integer pageSize,
            @RequestParam(required = false) Long id,
            @RequestParam(required = false) Long orderId,
            @RequestParam(required = false) String orderSn,
            @RequestParam(required = false) Integer status) {
        int safePageNum = Math.max(pageNum == null ? 1 : pageNum, 1);
        int safePageSize = Math.min(Math.max(pageSize == null ? 10 : pageSize, 1), 100);
        LambdaQueryWrapper<ReturnApplyDO> wrapper = new LambdaQueryWrapper<ReturnApplyDO>()
                .orderByDesc(ReturnApplyDO::getId);
        if (id != null && id > 0) wrapper.eq(ReturnApplyDO::getId, id);
        if (orderId != null && orderId > 0) wrapper.eq(ReturnApplyDO::getOrderId, orderId);
        if (orderSn != null && !orderSn.isBlank()) wrapper.eq(ReturnApplyDO::getOrderSn, orderSn.trim());
        if (status != null) wrapper.eq(ReturnApplyDO::getStatus, status);
        return ApiResponse.success(returnApplyMapper.selectPage(new Page<>(safePageNum, safePageSize), wrapper));
    }

    @Operation(summary = "批量删除退货申请")
    @PostMapping("/delete")
    public ApiResponse<Void> delete(@RequestParam String ids) {
        List<Long> idList = Arrays.stream(ids.split(","))
                .map(String::trim).map(Long::parseLong).collect(Collectors.toList());
        returnApplyMapper.deleteByIds(idList);
        return ApiResponse.success();
    }

    @Operation(summary = "修改退货申请状态")
    @PostMapping("/update/status/{id}")
    public ApiResponse<Void> updateStatus(
            @PathVariable Long id,
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestBody Map<String, Object> params) {
        ReturnApplyDO entity = returnApplyMapper.selectById(id);
        if (entity == null) {
            throw new ResponseStatusException(HttpStatus.NOT_FOUND, "Return application not found");
        }
        if (userId == null || userId <= 0) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Authenticated user is required");
        }
        Integer status = params.containsKey("status")
                ? Integer.valueOf(String.valueOf(params.get("status")))
                : null;
        if (status == null || !List.of(1, 2, 3).contains(status)) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Invalid return application status");
        }
        boolean validTransition = (entity.getStatus() == 0 && (status == 1 || status == 3))
                || (entity.getStatus() == 1 && status == 2);
        if (!validTransition) {
            throw new ResponseStatusException(HttpStatus.CONFLICT, "Invalid return application status transition");
        }
        if (status == 1) {
            if (!params.containsKey("companyAddressId") || !params.containsKey("returnAmount")) {
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Return address and amount are required");
            }
            Long addressId = Long.valueOf(String.valueOf(params.get("companyAddressId")));
            java.math.BigDecimal amount = new java.math.BigDecimal(String.valueOf(params.get("returnAmount")));
            if (addressId <= 0 || amount.signum() < 0
                    || entity.getProductRealPrice() == null || entity.getProductCount() == null) {
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Invalid return address or amount");
            }
            java.math.BigDecimal maximumAmount = entity.getProductRealPrice()
                    .multiply(java.math.BigDecimal.valueOf(entity.getProductCount()));
            if (amount.compareTo(maximumAmount) > 0) {
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Return amount exceeds the order amount");
            }
            entity.setCompanyAddressId(addressId);
            entity.setReturnAmount(amount);
            entity.setHandleMan(String.valueOf(userId));
            entity.setHandleTime(java.time.LocalDateTime.now());
        }
        if (status == 3) {
            String note = String.valueOf(params.getOrDefault("handleNote", "")).trim();
            if (note.isEmpty()) {
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "A rejection reason is required");
            }
            entity.setHandleNote(note);
            entity.setHandleMan(String.valueOf(userId));
            entity.setHandleTime(java.time.LocalDateTime.now());
        }
        if (status == 2) {
            entity.setReceiveNote(String.valueOf(params.getOrDefault("receiveNote", "")).trim());
            entity.setReceiveMan(String.valueOf(userId));
            entity.setReceiveTime(java.time.LocalDateTime.now());
        }
        entity.setStatus(status);
        returnApplyMapper.updateById(entity);
        return ApiResponse.success();
    }
}
