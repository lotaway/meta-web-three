package com.metawebthree.order.interfaces.rpc;

import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import com.metawebthree.common.constants.PaginationConstants;
import com.metawebthree.common.generated.rpc.*;
import com.metawebthree.common.generated.rpc.google.type.Money;
import com.metawebthree.common.utils.ValidationUtils;
import com.metawebthree.common.security.PromotionOrderSigner;
import com.metawebthree.order.application.AdminOrderQueryService;
import com.metawebthree.order.application.OrderApplicationService;
import com.metawebthree.order.application.OrderApplicationService.OrderItemCreate;
import com.metawebthree.order.domain.model.OrderDO;
import com.metawebthree.order.infrastructure.client.InventoryClient;
import com.metawebthree.order.domain.model.OrderItemDO;
import com.metawebthree.order.domain.model.ReturnApplyDO;
import com.metawebthree.order.infrastructure.persistence.mapper.OrderItemMapper;
import com.metawebthree.order.infrastructure.persistence.mapper.OrderMapper;
import com.metawebthree.order.infrastructure.persistence.mapper.ReturnApplyMapper;
import lombok.extern.slf4j.Slf4j;
import org.apache.dubbo.config.annotation.DubboService;
import org.springframework.stereotype.Component;
import org.springframework.beans.factory.annotation.Value;

import java.math.BigDecimal;
import java.time.LocalDateTime;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.stream.Collectors;

@DubboService
@Component
@Slf4j
public class OrderRpcService implements OrderService {

    private static final String DEFAULT_CURRENCY = "USD";
    private static final long NANOS_PER_UNIT = 1_000_000_000L;

    private final AdminOrderQueryService queryService;
    private final OrderMapper orderMapper;
    private final OrderItemMapper orderItemMapper;
    private final ReturnApplyMapper returnApplyMapper;
    private final InventoryClient inventoryClient;
    private final OrderApplicationService orderApplicationService;

    @Value("${promotion.order.signing-secret:}")
    private String promotionSigningSecret;

    public OrderRpcService(AdminOrderQueryService queryService,
                           OrderMapper orderMapper,
                           OrderItemMapper orderItemMapper,
                           ReturnApplyMapper returnApplyMapper,
                           InventoryClient inventoryClient,
                           OrderApplicationService orderApplicationService) {
        this.queryService = queryService;
        this.orderMapper = orderMapper;
        this.orderItemMapper = orderItemMapper;
        this.returnApplyMapper = returnApplyMapper;
        this.inventoryClient = inventoryClient;
        this.orderApplicationService = orderApplicationService;
    }

    @Override
    public GetOrderStatusDistributionResponse getOrderStatusDistribution(GetOrderStatusDistributionRequest request) {
        try {
            Map<String, Long> distribution = queryService.getOrderStatusDistribution();
            return GetOrderStatusDistributionResponse.newBuilder()
                    .putAllDistribution(distribution)
                    .build();
        } catch (Exception e) {
            log.error("Failed to get order status distribution", e);
            return GetOrderStatusDistributionResponse.newBuilder()
                    .putAllDistribution(new HashMap<>())
                    .build();
        }
    }

    @Override
    public GetPendingOrdersCountResponse getPendingOrdersCount(GetPendingOrdersCountRequest request) {
        try {
            Long count = queryService.getPendingOrdersCount();
            return GetPendingOrdersCountResponse.newBuilder()
                    .setCount(count)
                    .build();
        } catch (Exception e) {
            log.error("Failed to get pending orders count", e);
            return GetPendingOrdersCountResponse.newBuilder()
                    .setCount(0L)
                    .build();
        }
    }

    @Override
    public GetPendingPaymentsCountResponse getPendingPaymentsCount(GetPendingPaymentsCountRequest request) {
        try {
            Long count = queryService.getPendingPaymentsCount();
            return GetPendingPaymentsCountResponse.newBuilder()
                    .setCount(count)
                    .build();
        } catch (Exception e) {
            log.error("Failed to get pending payments count", e);
            return GetPendingPaymentsCountResponse.newBuilder()
                    .setCount(0L)
                    .build();
        }
    }

    @Override
    public CompletableFuture<GetOrderStatusDistributionResponse> getOrderStatusDistributionAsync(GetOrderStatusDistributionRequest request) {
        return CompletableFuture.completedFuture(getOrderStatusDistribution(request));
    }

    @Override
    public CompletableFuture<GetPendingOrdersCountResponse> getPendingOrdersCountAsync(GetPendingOrdersCountRequest request) {
        return CompletableFuture.completedFuture(getPendingOrdersCount(request));
    }

    @Override
    public CompletableFuture<GetPendingPaymentsCountResponse> getPendingPaymentsCountAsync(GetPendingPaymentsCountRequest request) {
        return CompletableFuture.completedFuture(getPendingPaymentsCount(request));
    }

    @Override
    public GetHotProductsResponse getHotProducts(GetHotProductsRequest request) {
        try {
            int limit = request.getLimit() > 0 ? request.getLimit() : 10;
            List<Map<String, Object>> results = queryService.getHotProducts(limit);
            List<HotProductInfo> products = toHotProductInfos(results);
            return GetHotProductsResponse.newBuilder().addAllProducts(products).build();
        } catch (Exception e) {
            log.error("Failed to get hot products", e);
            return GetHotProductsResponse.newBuilder().build();
        }
    }

    private List<HotProductInfo> toHotProductInfos(List<Map<String, Object>> results) {
        return results.stream()
                .map(row -> HotProductInfo.newBuilder()
                        .setProductId(getLongValue(row, "productId"))
                        .setProductName(getStringValue(row, "productName"))
                        .setSalesCount(getLongValue(row, "salesCount"))
                        .setSalesAmount(getLongValue(row, "salesAmount"))
                        .build())
                .collect(Collectors.toList());
    }

    @Override
    public GetSalesByHourTodayResponse getSalesByHourToday(GetSalesByHourTodayRequest request) {
        try {
            List<Map<String, Object>> results = queryService.getSalesByHourToday();
            List<SalesByHourInfo> hourlyData = toSalesByHourInfos(results);
            return GetSalesByHourTodayResponse.newBuilder().addAllHourlyData(hourlyData).build();
        } catch (Exception e) {
            log.error("Failed to get sales by hour today", e);
            return GetSalesByHourTodayResponse.newBuilder().build();
        }
    }

    private List<SalesByHourInfo> toSalesByHourInfos(List<Map<String, Object>> results) {
        return results.stream()
                .map(row -> SalesByHourInfo.newBuilder()
                        .setHour(getIntValue(row, "hour"))
                        .setSales(getLongValue(row, "sales"))
                        .setOrders(getIntValue(row, "orders"))
                        .build())
                .collect(Collectors.toList());
    }

    @Override
    public CompletableFuture<GetHotProductsResponse> getHotProductsAsync(GetHotProductsRequest request) {
        return CompletableFuture.completedFuture(getHotProducts(request));
    }

    @Override
    public CompletableFuture<GetSalesByHourTodayResponse> getSalesByHourTodayAsync(GetSalesByHourTodayRequest request) {
        return CompletableFuture.completedFuture(getSalesByHourToday(request));
    }

    @Override
    public CreateReturnApplyResponse createReturnApply(CreateReturnApplyRequest request) {
        try {
            if (request.getOrderId() <= 0 || request.getUserId() <= 0 || request.getReason().isBlank()) {
                return CreateReturnApplyResponse.newBuilder()
                        .setSuccess(false)
                        .setMessage("Order ID, user ID and return reason are required")
                        .build();
            }
            OrderDO order = orderMapper.selectById(request.getOrderId());
            if (order == null) {
                return CreateReturnApplyResponse.newBuilder()
                        .setSuccess(false)
                        .setMessage("Order not found")
                        .build();
            }
            if (!java.util.Objects.equals(order.getUserId(), request.getUserId())) {
                return CreateReturnApplyResponse.newBuilder()
                        .setSuccess(false)
                        .setMessage("Order does not belong to the requesting user")
                        .build();
            }
            if (!"PAID".equals(order.getOrderStatus())
                    && !"SHIPPED".equals(order.getOrderStatus())
                    && !"COMPLETED".equals(order.getOrderStatus())) {
                return CreateReturnApplyResponse.newBuilder()
                        .setSuccess(false)
                        .setMessage("Order status does not allow a return application")
                        .build();
            }
            ReturnApplyDO returnApply = new ReturnApplyDO();
            returnApply.setOrderId(request.getOrderId());
            returnApply.setOrderSn(order.getOrderNo());
            returnApply.setReason(request.getReason().trim());
            returnApply.setStatus(0);
            returnApply.setCreateTime(LocalDateTime.now());
            if (returnApplyMapper.insert(returnApply) <= 0) {
                return CreateReturnApplyResponse.newBuilder()
                        .setSuccess(false)
                        .setMessage("Return application was not persisted")
                        .build();
            }
            return CreateReturnApplyResponse.newBuilder()
                    .setSuccess(true)
                    .setMessage("Return apply created successfully")
                    .build();
        } catch (Exception e) {
            log.error("Failed to create return apply", e);
            return CreateReturnApplyResponse.newBuilder()
                    .setSuccess(false)
                    .setMessage("Failed to create return apply: " + e.getMessage())
                    .build();
        }
    }

    @Override
    public CompletableFuture<CreateReturnApplyResponse> createReturnApplyAsync(CreateReturnApplyRequest request) {
        return CompletableFuture.completedFuture(createReturnApply(request));
    }

    @Override
    public QueryLogisticsResponse queryLogistics(QueryLogisticsRequest request) {
        if (request == null || request.getOrderId() <= 0) {
            throw new IllegalArgumentException("A valid order ID is required");
        }
        OrderDO order = orderMapper.selectById(request.getOrderId());
        if (order == null) {
            return QueryLogisticsResponse.newBuilder().build();
        }
        return QueryLogisticsResponse.newBuilder()
                .setLogisticsCompany(order.getDeliveryCompany() == null ? "" : order.getDeliveryCompany())
                .setTrackingNumber(order.getDeliverySn() == null ? "" : order.getDeliverySn())
                .build();
    }

    @Override
    public CompletableFuture<QueryLogisticsResponse> queryLogisticsAsync(QueryLogisticsRequest request) {
        return CompletableFuture.completedFuture(queryLogistics(request));
    }

    @Override
    public GetOrderByIdResponse getOrderById(GetOrderByIdRequest request) {
        OrderDO order = orderMapper.selectById(request.getOrderId());
        if (order == null) {
            return GetOrderByIdResponse.newBuilder().build();
        }
        return GetOrderByIdResponse.newBuilder().setOrder(toDto(order)).build();
    }

    @Override
    public CompletableFuture<GetOrderByIdResponse> getOrderByIdAsync(GetOrderByIdRequest request) {
        return CompletableFuture.completedFuture(getOrderById(request));
    }

    @Override
    public GetOrderByOrderNoResponse getOrderByOrderNo(GetOrderByOrderNoRequest request) {
        try {
            OrderDO order = orderMapper.selectOne(
                    new com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper<OrderDO>()
                            .eq(OrderDO::getOrderNo, request.getOrderNo()));
            if (order == null) {
                return GetOrderByOrderNoResponse.newBuilder().build();
            }
            return GetOrderByOrderNoResponse.newBuilder().setOrder(toDto(order)).build();
        } catch (Exception e) {
            log.error("Failed to get order by orderNo", e);
            return GetOrderByOrderNoResponse.newBuilder().build();
        }
    }

    @Override
    public CompletableFuture<GetOrderByOrderNoResponse> getOrderByOrderNoAsync(GetOrderByOrderNoRequest request) {
        return CompletableFuture.completedFuture(getOrderByOrderNo(request));
    }

    @Override
    public ListOrdersResponse listOrders(ListOrdersRequest request) {
        try {
            int page = request.getPage() > 0 ? request.getPage() : PaginationConstants.DEFAULT_PAGE;
            int size = request.getSize() > 0 ? request.getSize() : PaginationConstants.DEFAULT_SIZE;
            Page<OrderDO> mpPage = new Page<>(page, size);
            com.baomidou.mybatisplus.core.metadata.IPage<OrderDO> pageResult = orderMapper.selectPage(mpPage,
                    new com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper<OrderDO>()
                            .orderByDesc(OrderDO::getCreatedAt));
            List<OrderDTO> dtos = pageResult.getRecords().stream().map(this::toDto).toList();
            return ListOrdersResponse.newBuilder()
                    .setPage(page)
                    .setSize(size)
                    .setTotal(pageResult.getTotal())
                    .addAllOrders(dtos)
                    .build();
        } catch (Exception e) {
            log.error("Failed to list orders", e);
            return ListOrdersResponse.newBuilder().build();
        }
    }

    @Override
    public CompletableFuture<ListOrdersResponse> listOrdersAsync(ListOrdersRequest request) {
        return CompletableFuture.completedFuture(listOrders(request));
    }

    @Override
    public GetOrderByUserIdResponse getOrderByUserId(GetOrderByUserIdRequest request) {
        try {
            List<OrderDO> orders = orderMapper.selectList(
                    new com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper<OrderDO>()
                            .eq(OrderDO::getUserId, request.getUserId())
                            .orderByDesc(OrderDO::getCreatedAt));
            List<OrderDTO> dtos = orders.stream().map(this::toDto).toList();
            return GetOrderByUserIdResponse.newBuilder().addAllOrders(dtos).build();
        } catch (Exception e) {
            log.error("Failed to get orders by userId", e);
            return GetOrderByUserIdResponse.newBuilder().build();
        }
    }

    @Override
    public CompletableFuture<GetOrderByUserIdResponse> getOrderByUserIdAsync(GetOrderByUserIdRequest request) {
        return CompletableFuture.completedFuture(getOrderByUserId(request));
    }

    @Override
    public PaySuccessResponse paySuccess(PaySuccessRequest request) {
        try {
            if (request.getOrderId() == 0L) {
                return failPaySuccess("Order id is required");
            }
            if (request.getTransactionId().isBlank()) {
                return failPaySuccess("Transaction id is required");
            }
            if (request.getChannel().isBlank()) {
                return failPaySuccess("Payment channel is required");
            }
            OrderDO order = orderMapper.selectById(request.getOrderId());
            if (order == null) {
                return failPaySuccess("Order not found");
            }
            String orderStatus = order.getOrderStatus();
            if ("PAID".equals(orderStatus) || "SHIPPED".equals(orderStatus)
                    || "DELIVERED".equals(orderStatus) || "COMPLETED".equals(orderStatus)) {
                return PaySuccessResponse.newBuilder()
                        .setSuccess(true)
                        .setMessage("Order already paid")
                        .build();
            }
            if (!"CREATED".equals(orderStatus)) {
                return failPaySuccess("Order status " + orderStatus + " does not allow payment");
            }
            PaySuccessResponse amountCheck = validatePaymentAmount(order, request.getTotalAmount());
            if (amountCheck != null) {
                return amountCheck;
            }
            int updated = orderMapper.update(null,
                    new com.baomidou.mybatisplus.core.conditions.update.LambdaUpdateWrapper<OrderDO>()
                            .eq(OrderDO::getId, request.getOrderId())
                            .eq(OrderDO::getOrderStatus, "CREATED")
                            .set(OrderDO::getOrderStatus, "PAID")
                            .set(OrderDO::getLegacyStatus, OrderDO.toLegacyStatus("PAID"))
                            .set(OrderDO::getPaymentTime, LocalDateTime.now())
                            .set(OrderDO::getPaymentType, request.getPayType()));
            if (updated > 0) {
                confirmInventory(request.getOrderId());
                return PaySuccessResponse.newBuilder()
                        .setSuccess(true)
                        .setMessage("Payment processed successfully")
                        .build();
            }
            OrderDO latest = orderMapper.selectById(request.getOrderId());
            if (latest != null && "PAID".equals(latest.getOrderStatus())) {
                return PaySuccessResponse.newBuilder()
                        .setSuccess(true)
                        .setMessage("Order already paid")
                        .build();
            }
            return failPaySuccess("Concurrent order status change, payment rejected");
        } catch (Exception e) {
            log.error("Failed to process payment", e);
            return PaySuccessResponse.newBuilder()
                    .setSuccess(false)
                    .setMessage("Payment failed: " + e.getMessage())
                    .build();
        }
    }

    private PaySuccessResponse validatePaymentAmount(OrderDO order, String totalAmount) {
        if (totalAmount == null || totalAmount.isBlank()) {
            return null;
        }
        BigDecimal paidAmount;
        try {
            paidAmount = new BigDecimal(totalAmount);
        } catch (NumberFormatException e) {
            return failPaySuccess("Invalid total_amount: " + totalAmount);
        }
        if (order.getOrderAmount() != null && order.getOrderAmount().compareTo(paidAmount) != 0) {
            return failPaySuccess("Payment amount mismatch: expected " + order.getOrderAmount() + " but got " + paidAmount);
        }
        return null;
    }

    private PaySuccessResponse failPaySuccess(String message) {
        return PaySuccessResponse.newBuilder().setSuccess(false).setMessage(message).build();
    }

    private void confirmInventory(Long orderId) {
        try {
            if (!inventoryClient.confirmInventoryReservation(orderId, "Order payment confirmed")) {
                log.warn("Inventory confirmation returned false for orderId: {}", orderId);
            }
        } catch (Exception e) {
            log.error("Inventory confirmation failed for orderId: {}", orderId, e);
        }
    }

    @Override
    public CompletableFuture<PaySuccessResponse> paySuccessAsync(PaySuccessRequest request) {
        return CompletableFuture.completedFuture(paySuccess(request));
    }

    @Override
    public CloseOrderResponse closeOrder(CloseOrderRequest request) {
        try {
            String ids = request.getIds();
            if (ids == null || ids.isEmpty()) {
                return CloseOrderResponse.newBuilder()
                        .setSuccess(false)
                        .setMessage("Order ids is empty")
                        .build();
            }
            List<Long> orderIds = Arrays.stream(ids.split(","))
                    .map(String::trim)
                    .map(Long::parseLong)
                    .toList();
            boolean allClosed = true;
            for (Long orderId : orderIds) {
                OrderDO order = orderMapper.selectById(orderId);
                if (order == null || !orderApplicationService.cancelOrder(orderId, order.getUserId())) {
                    allClosed = false;
                }
            }
            return CloseOrderResponse.newBuilder()
                    .setSuccess(allClosed)
                    .setMessage(allClosed ? "Order closed successfully" : "One or more orders could not be closed")
                    .build();
        } catch (Exception e) {
            log.error("Failed to close order", e);
            return CloseOrderResponse.newBuilder()
                    .setSuccess(false)
                    .setMessage("Failed to close order: " + e.getMessage())
                    .build();
        }
    }

    @Override
    public CompletableFuture<CloseOrderResponse> closeOrderAsync(CloseOrderRequest request) {
        return CompletableFuture.completedFuture(closeOrder(request));
    }

    @Override
    public CreateOrderResponse createOrder(CreateOrderRequest request) {
        if (request == null || request.getItemsList().isEmpty() || request.getShippingAddressId() <= 0) {
            return CreateOrderResponse.newBuilder().setSuccess(false).setMessage("Order request is incomplete").build();
        }
        try {
            List<OrderItemCreate> items = request.getItemsList().stream().map(this::toOrderItemCreate).toList();
            Long orderId = orderApplicationService.createOrder(
                    request.getUserId(), request.getOrderRemark(), items, request.getShippingAddressId(), null, null);
            OrderDO order = orderMapper.selectById(orderId);
            return CreateOrderResponse.newBuilder()
                    .setOrderId(orderId)
                    .setOrderNo(order.getOrderNo())
                    .setSuccess(true)
                    .setMessage("Order created successfully")
                    .build();
        } catch (RuntimeException e) {
            log.error("Failed to create order", e);
            return CreateOrderResponse.newBuilder().setSuccess(false).setMessage(e.getMessage()).build();
        }
    }


    @Override
    public CreateOrderResponse getPromotionalOrder(GetPromotionalOrderRequest request) {
        if (request == null || request.getUserId() <= 0 || request.getPromotionId() <= 0
                || request.getPromotionType().isBlank() || request.getIdempotencyKey().isBlank()) {
            return CreateOrderResponse.newBuilder().setSuccess(false)
                    .setMessage("Promotional order lookup request is incomplete").build();
        }
        String requestKey = request.getPromotionType() + ":" + request.getPromotionId()
                + ":" + request.getUserId() + ":" + request.getIdempotencyKey();
        OrderDO order = orderMapper.selectOne(
                new com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper<OrderDO>()
                        .eq(OrderDO::getUserId, request.getUserId())
                        .eq(OrderDO::getPromotionType, request.getPromotionType())
                        .eq(OrderDO::getPromotionId, request.getPromotionId())
                        .eq(OrderDO::getPromotionRequestKey, requestKey));
        if (order == null) {
            return CreateOrderResponse.newBuilder().setSuccess(false)
                    .setMessage("Promotional order was not found").build();
        }
        return CreateOrderResponse.newBuilder().setSuccess(true)
                .setOrderId(order.getId())
                .setOrderNo(order.getOrderNo())
                .setMessage("Promotional order recovered").build();
    }

    @Override
    public CompletableFuture<CreateOrderResponse> getPromotionalOrderAsync(GetPromotionalOrderRequest request) {
        return CompletableFuture.completedFuture(getPromotionalOrder(request));
    }

    @Override
    public RefundOrderResponse refundOrder(RefundOrderRequest request) {
        if (request == null || request.getOrderId() <= 0 || request.getUserId() <= 0
                || request.getReason().isBlank()) {
            return RefundOrderResponse.newBuilder().setSuccess(false)
                    .setMessage("Order ID, user ID and refund reason are required").build();
        }
        try {
            boolean refunded = orderApplicationService.refundOrder(
                    request.getOrderId(), request.getUserId(), request.getReason());
            return RefundOrderResponse.newBuilder().setSuccess(refunded)
                    .setMessage(refunded ? "Order refunded successfully" : "Order is not eligible for refund").build();
        } catch (RuntimeException error) {
            log.error("Failed to refund order {}", request.getOrderId(), error);
            return RefundOrderResponse.newBuilder().setSuccess(false).setMessage(error.getMessage()).build();
        }
    }

    @Override
    public CompletableFuture<RefundOrderResponse> refundOrderAsync(RefundOrderRequest request) {
        return CompletableFuture.completedFuture(refundOrder(request));
    }

    @Override
    public CreateOrderResponse createPromotionalOrder(CreatePromotionalOrderRequest request) {
        if (request == null || request.getUserId() <= 0 || request.getProductId() <= 0
                || request.getSkuId() <= 0 || request.getQuantity() <= 0
                || request.getShippingAddressId() <= 0 || request.getPromotionId() <= 0
                || request.getIdempotencyKey().isBlank() || request.getIdempotencyKey().length() > 128
                || request.getTimestamp() <= 0) {
            return CreateOrderResponse.newBuilder()
                    .setSuccess(false)
                    .setMessage("Promotional order request is incomplete")
                    .build();
        }
        try {
            long now = System.currentTimeMillis();
            if (request.getTimestamp() < now - 120_000 || request.getTimestamp() > now + 120_000) {
                return CreateOrderResponse.newBuilder()
                        .setSuccess(false)
                        .setMessage("Promotional order signature has expired")
                        .build();
            }
            if (!"LIVE".equals(request.getPromotionType()) && !"GROUP_BUY".equals(request.getPromotionType())) {
                return CreateOrderResponse.newBuilder()
                        .setSuccess(false)
                        .setMessage("Unsupported promotion type")
                        .build();
            }
            BigDecimal unitPrice = new BigDecimal(request.getUnitPrice());
            PromotionOrderSigner.Payload payload = new PromotionOrderSigner.Payload(
                    request.getUserId(),
                    request.getProductId(),
                    request.getSkuId(),
                    request.getSkuCode(),
                    request.getQuantity(),
                    request.getShippingAddressId(),
                    request.getPromotionType(),
                    request.getPromotionId(),
                    unitPrice,
                    request.getIdempotencyKey(),
                    request.getTimestamp());
            if (!PromotionOrderSigner.verify(promotionSigningSecret, payload, request.getSignature())) {
                return CreateOrderResponse.newBuilder()
                        .setSuccess(false)
                        .setMessage("Promotional order signature is invalid")
                        .build();
            }
            String requestKey = request.getPromotionType() + ":" + request.getPromotionId()
                    + ":" + request.getUserId() + ":" + request.getIdempotencyKey();
            String requestHash = PromotionOrderSigner.fingerprint(payload);
            OrderItemCreate item = new OrderItemCreate();
            item.setProductId(request.getProductId());
            item.setSkuId(request.getSkuId());
            item.setSkuCode(request.getSkuCode());
            item.setQuantity(request.getQuantity());
            String remark = "PROMOTION:" + request.getPromotionType() + ":" + request.getPromotionId()
                    + ":" + request.getRemark();
            Long orderId = orderApplicationService.createPromotionalOrder(
                    request.getUserId(), remark, List.of(item), request.getShippingAddressId(),
                    unitPrice, request.getPromotionType(), request.getPromotionId(), requestKey, requestHash);
            OrderDO order = orderMapper.selectById(orderId);
            if (order == null) {
                throw new IllegalStateException("Promotional order was not persisted");
            }
            return CreateOrderResponse.newBuilder()
                    .setOrderId(orderId)
                    .setOrderNo(order.getOrderNo())
                    .setSuccess(true)
                    .setMessage("Promotional order created successfully")
                    .build();
        } catch (RuntimeException error) {
            log.error("Failed to create promotional order", error);
            return CreateOrderResponse.newBuilder()
                    .setSuccess(false)
                    .setMessage(error.getMessage())
                    .build();
        }
    }

    @Override
    public CompletableFuture<CreateOrderResponse> createPromotionalOrderAsync(CreatePromotionalOrderRequest request) {
        return CompletableFuture.completedFuture(createPromotionalOrder(request));
    }

    private OrderItemCreate toOrderItemCreate(OrderItemProto item) {
        OrderItemCreate request = new OrderItemCreate();
        request.setProductId(item.getProductId());
        request.setSkuId(item.getSkuId());
        request.setSkuCode(item.getSku());
        request.setQuantity(item.getQuantity());
        return request;
    }

    @Override
    public CompletableFuture<CreateOrderResponse> createOrderAsync(CreateOrderRequest request) {
        return CompletableFuture.completedFuture(createOrder(request));
    }

    private OrderDTO toDto(OrderDO o) {
        Money money = toMoney(o.getOrderAmount(), DEFAULT_CURRENCY);
        return OrderDTO.newBuilder()
                .setId(o.getId())
                .setUserId(o.getUserId())
                .setOrderNo(o.getOrderNo())
                .setOrderStatus(toOrderStatus(o.getOrderStatus()))
                .setOrderType(toOrderType(o.getOrderType()))
                .setOrderAmount(money)
                .setOrderRemark(o.getOrderRemark() == null ? "" : o.getOrderRemark())
                .build();
    }

    private OrderType toOrderType(String type) {
        if (type == null) {
            return OrderType.ORDER_TYPE_UNSPECIFIED;
        }
        switch (type) {
            case "NORMAL":
                return OrderType.ORDER_TYPE_NORMAL;
            case "PREORDER":
                return OrderType.ORDER_TYPE_PREORDER;
            case "CUSTOM":
                return OrderType.ORDER_TYPE_CUSTOM;
            default:
                return OrderType.ORDER_TYPE_UNSPECIFIED;
        }
    }

    private OrderStatus toOrderStatus(String status) {
        if (status == null) {
            return OrderStatus.ORDER_STATUS_UNSPECIFIED;
        }
        switch (status) {
            case "PENDING_PAYMENT":
                return OrderStatus.ORDER_STATUS_PENDING_PAYMENT;
            case "PAID":
                return OrderStatus.ORDER_STATUS_PAID;
            case "SHIPPED":
                return OrderStatus.ORDER_STATUS_SHIPPED;
            case "DELIVERED":
                return OrderStatus.ORDER_STATUS_DELIVERED;
            case "COMPLETED":
                return OrderStatus.ORDER_STATUS_COMPLETED;
            case "CANCELLED":
            case "CANCELED":
                return OrderStatus.ORDER_STATUS_CANCELLED;
            case "REFUNDING":
                return OrderStatus.ORDER_STATUS_REFUNDING;
            default:
                return OrderStatus.ORDER_STATUS_UNSPECIFIED;
        }
    }

    private BigDecimal fromMoney(Money money) {
        if (money == null) {
            return BigDecimal.ZERO;
        }
        return BigDecimal.valueOf(money.getUnits())
                .add(BigDecimal.valueOf(money.getNanos(), 9));
    }

    private Money toMoney(BigDecimal amount, String currency) {
        long units = amount.longValue();
        BigDecimal nanosDecimal = amount.subtract(BigDecimal.valueOf(units)).multiply(BigDecimal.valueOf(NANOS_PER_UNIT));
        int nanos = ValidationUtils.safeIntFromLong(nanosDecimal.longValue(), "nanos");
        return Money.newBuilder().setCurrencyCode(currency).setUnits(units).setNanos(nanos).build();
    }

    private Long getLongValue(Map<String, Object> row, String key) {
        Object value = row.get(key);
        if (value == null) return 0L;
        if (value instanceof Number) return ((Number) value).longValue();
        try { return Long.parseLong(value.toString()); } catch (NumberFormatException e) { return 0L; }
    }

    private Integer getIntValue(Map<String, Object> row, String key) {
        Object value = row.get(key);
        if (value == null) return 0;
        if (value instanceof Number) return ((Number) value).intValue();
        try { return Integer.parseInt(value.toString()); } catch (NumberFormatException e) { return 0; }
    }

    private String getStringValue(Map<String, Object> row, String key) {
        Object value = row.get(key);
        return value != null ? value.toString() : "";
    }
}
