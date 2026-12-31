package com.metawebthree.order.application;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.stream.Collectors;

import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.beans.factory.annotation.Value;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.conditions.update.LambdaUpdateWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.cart.application.CartService;
import com.metawebthree.cart.dto.CartItemDTO;
import com.metawebthree.common.enums.ResponseStatus;
import com.metawebthree.common.exception.BusinessException;
import com.metawebthree.common.generated.rpc.GetProductBySkuRequest;
import com.metawebthree.common.generated.rpc.GetProductBySkuIdRequest;
import com.metawebthree.common.generated.rpc.GetProductBySkuResponse;
import com.metawebthree.common.generated.rpc.GetProductDetailRequest;
import com.metawebthree.common.generated.rpc.GetProductDetailResponse;
import com.metawebthree.common.generated.rpc.MemberAddressProto;
import com.metawebthree.common.generated.rpc.ProductDetailProto;
import com.metawebthree.order.domain.model.OrderDO;
import com.metawebthree.order.domain.model.OrderItemDO;
import com.metawebthree.order.domain.ports.CommissionSettlementPort;
import com.metawebthree.order.domain.ports.PaymentRefundPort;
import com.metawebthree.order.infrastructure.client.InventoryClient;
import com.metawebthree.order.infrastructure.client.OrderPromotionClient;
import com.metawebthree.order.infrastructure.client.UserClient;
import com.metawebthree.order.infrastructure.persistence.mapper.OrderItemMapper;
import com.metawebthree.order.infrastructure.persistence.mapper.OrderMapper;
import com.metawebthree.promotion.application.CouponCommandService;
import com.metawebthree.promotion.application.CouponQueryService;
import com.metawebthree.promotion.domain.enums.CouponStatus;
import com.metawebthree.promotion.domain.model.Coupon;
import com.metawebthree.promotion.domain.model.CouponType;

import lombok.Data;
import lombok.extern.slf4j.Slf4j;

@Slf4j
@Service
public class OrderApplicationService {
    private final OrderMapper orderMapper;
    private final OrderItemMapper orderItemMapper;
    private final CommissionSettlementPort commissionSettlementPort;
    private final OrderEventPublisher eventPublisher;
    private final OrderPromotionClient promotionClient;
    private final UserClient userClient;
    private final InventoryClient inventoryClient;
    private final PaymentRefundPort paymentRefundPort;
    private final CartService cartService;
    private final CouponQueryService couponQueryService;
    private final CouponCommandService couponCommandService;
    @org.apache.dubbo.config.annotation.DubboReference(check = false, lazy = true)
    private com.metawebthree.common.generated.rpc.ProductService productService;

    @Value("${commission.return-window-days}")
    private int returnWindowDays;

    @Value("${inventory.default-warehouse-code:WH001}")
    private String defaultWarehouseCode;

    /** How many membership points are worth one unit of currency. */
    @Value("${order.points-per-currency-unit:100}")
    private int pointsPerCurrencyUnit;

    public OrderApplicationService(OrderMapper orderMapper, OrderItemMapper orderItemMapper,
            CommissionSettlementPort commissionSettlementPort,
            OrderEventPublisher eventPublisher,
            OrderPromotionClient promotionClient,
            UserClient userClient,
            InventoryClient inventoryClient,
            PaymentRefundPort paymentRefundPort,
            CartService cartService,
            CouponQueryService couponQueryService,
            CouponCommandService couponCommandService) {
        this.orderMapper = orderMapper;
        this.orderItemMapper = orderItemMapper;
        this.commissionSettlementPort = commissionSettlementPort;
        this.eventPublisher = eventPublisher;
        this.promotionClient = promotionClient;
        this.userClient = userClient;
        this.inventoryClient = inventoryClient;
        this.paymentRefundPort = paymentRefundPort;
        this.cartService = cartService;
        this.couponQueryService = couponQueryService;
        this.couponCommandService = couponCommandService;
    }

    @Transactional
    public Long createOrder(Long userId, String remark, List<OrderItemCreate> items,
            Long memberReceiveAddressId, Long couponId, Integer useIntegration) {
        if (items == null || items.isEmpty()) {
            throw new BusinessException(ResponseStatus.PARAM_MISSING_ERROR, "Order must contain at least one item");
        }
        if (userId == null) throw new BusinessException(ResponseStatus.PARAM_MISSING_ERROR, "Missing userId");
        MemberAddressProto address = resolveDeliveryAddress(userId, memberReceiveAddressId);
        List<PricedItem> pricedItems = priceItems(items);
        BigDecimal subtotal = calculateSubtotal(pricedItems);
        Discounts discounts = applyDiscounts(userId, subtotal, couponId, useIntegration);
        Long orderId = IdWorker.getId();
        String orderNo = String.valueOf(IdWorker.getId());
        OrderDO order = buildOrder(orderId, orderNo, userId, remark, memberReceiveAddressId, couponId, useIntegration, address, subtotal, discounts);
        persistOrder(orderId, orderNo, userId, buildOrderItems(pricedItems), order, discounts);
        return orderId;
    }

    @Transactional
    public Long createPromotionalOrder(Long userId, String remark, List<OrderItemCreate> items,
            Long memberReceiveAddressId, BigDecimal trustedUnitPrice,
            String promotionType, Long promotionId,
            String promotionRequestKey, String promotionRequestHash) {
        if (items == null || items.size() != 1) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR,
                    "Promotional orders must contain exactly one item");
        }
        if (userId == null || userId <= 0 || memberReceiveAddressId == null || memberReceiveAddressId <= 0
                || trustedUnitPrice == null || trustedUnitPrice.signum() <= 0
                || promotionRequestKey == null || promotionRequestKey.isBlank()
                || promotionRequestHash == null || promotionRequestHash.isBlank()) {
            throw new BusinessException(ResponseStatus.PARAM_MISSING_ERROR,
                    "Promotional order identity, address and price are required");
        }
        OrderDO existing = orderMapper.selectOne(new LambdaQueryWrapper<OrderDO>()
                .eq(OrderDO::getPromotionRequestKey, promotionRequestKey));
        if (existing != null) {
            if (!Objects.equals(existing.getPromotionRequestHash(), promotionRequestHash)) {
                throw new BusinessException(ResponseStatus.PARAM_ERROR,
                        "Promotional order idempotency key was reused with different data");
            }
            return existing.getId();
        }
        MemberAddressProto address = resolveDeliveryAddress(userId, memberReceiveAddressId);
        List<PricedItem> pricedItems = priceItems(items, trustedUnitPrice);
        BigDecimal subtotal = calculateSubtotal(pricedItems);
        Discounts discounts = new Discounts(null, BigDecimal.ZERO, BigDecimal.ZERO, subtotal);
        Long orderId = IdWorker.getId();
        String orderNo = String.valueOf(IdWorker.getId());
        OrderDO order = buildOrder(orderId, orderNo, userId, remark, memberReceiveAddressId,
                null, 0, address, subtotal, discounts);
        order.setPromotionType(promotionType);
        order.setPromotionId(promotionId);
        order.setPromotionRequestKey(promotionRequestKey);
        order.setPromotionRequestHash(promotionRequestHash);
        persistOrder(orderId, orderNo, userId, buildOrderItems(pricedItems), order, discounts);
        return orderId;
    }

    private List<PricedItem> priceItems(List<OrderItemCreate> items) {
        return priceItems(items, null);
    }

    private List<PricedItem> priceItems(List<OrderItemCreate> items, BigDecimal trustedUnitPrice) {
        return items.stream().map(item -> priceLine(item, trustedUnitPrice)).collect(Collectors.toList());
    }

    private BigDecimal calculateSubtotal(List<PricedItem> items) {
        return items.stream().map(item -> item.lineTotal).reduce(BigDecimal.ZERO, BigDecimal::add);
    }

    private List<OrderItemDO> buildOrderItems(List<PricedItem> items) {
        return items.stream().map(item -> OrderItemDO.builder()
                .id(IdWorker.getId())
                .productId(item.productId)
                .productName(item.productName)
                .skuId(item.skuId)
                .quantity(item.quantity)
                .unitPrice(item.unitPrice)
                .totalPrice(item.lineTotal)
                .imageUrl(item.imageUrl)
                .build()).collect(Collectors.toList());
    }

    private OrderDO buildOrder(Long orderId, String orderNo, Long userId, String remark, Long addressId,
            Long couponId, Integer useIntegration, MemberAddressProto address, BigDecimal subtotal, Discounts discounts) {
        BigDecimal totalDiscount = discounts.couponDiscount.add(discounts.pointsDiscount);
        return OrderDO.builder()
                .id(orderId).userId(userId).orderNo(orderNo)
                .orderStatus("CREATED").orderType("NORMAL")
                .legacyStatus(OrderDO.toLegacyStatus("CREATED")).legacyOrderType(OrderDO.toLegacyOrderType("NORMAL"))
                .orderAmount(discounts.payAmount).totalAmount(subtotal)
                .freightAmount(BigDecimal.ZERO).promotionAmount(discounts.couponDiscount)
                .integrationAmount(discounts.pointsDiscount).couponAmount(discounts.couponDiscount).discountAmount(totalDiscount)
                .orderRemark(remark).memberReceiveAddressId(addressId).couponId(couponId).useIntegration(useIntegration)
                .receiverName(address.getName()).receiverPhone(address.getPhoneNumber()).receiverPostCode(address.getPostCode())
                .receiverProvince(address.getProvince()).receiverCity(address.getCity()).receiverRegion(address.getRegion())
                .receiverDetailAddress(address.getDetailAddress())
                .build();
    }

    private void persistOrder(Long orderId, String orderNo, Long userId,
            List<OrderItemDO> orderItems, OrderDO order, Discounts discounts) {
        List<Long> skuIds = orderItems.stream().map(OrderItemDO::getSkuId).collect(Collectors.toList());
        List<Integer> quantities = orderItems.stream().map(OrderItemDO::getQuantity).collect(Collectors.toList());
        boolean reserved = false;
        try {
            reserved = inventoryClient.reserveInventory(orderId, skuIds, quantities, defaultWarehouseCode, "Order creation");
            if (!reserved) throw new BusinessException(ResponseStatus.ORDER_CREATE_FAILED, "Insufficient inventory for order");
            orderMapper.insert(order);
            saveOrderItems(orderId, orderItems);
            consumeOrderCoupon(discounts, userId, orderNo);
            publishOrderCreated(orderId, orderNo, userId, discounts.payAmount, orderItems,
                    order.getPromotionType(), order.getPromotionId());
        } catch (RuntimeException e) {
            if (reserved) releaseInventoryQuietly(orderId, "Order creation compensation");
            throw e;
        }
    }

    private void saveOrderItems(Long orderId, List<OrderItemDO> items) {
        for (OrderItemDO item : items) {
            item.setOrderId(orderId);
            orderItemMapper.insert(item);
        }
    }

    private void consumeOrderCoupon(Discounts discounts, Long userId, String orderNo) {
        if (discounts.coupon != null) couponCommandService.consume(discounts.coupon.getCode(), userId, orderNo, null, null);
    }

    private void publishOrderCreated(Long orderId, String orderNo, Long userId, BigDecimal payable,
            List<OrderItemDO> items, String promotionType, Long promotionId) {
        List<OrderEventPublisher.OrderItemCreate> eventItems = items.stream()
                .map(this::toEventItem)
                .collect(Collectors.toList());
        eventPublisher.publishOrderCreated(orderId, orderNo, userId, payable, "USD",
                defaultWarehouseCode, eventItems, promotionType, promotionId);
    }

    private MemberAddressProto resolveDeliveryAddress(Long userId, Long addressId) {
        if (addressId == null) {
            throw new BusinessException(ResponseStatus.PARAM_MISSING_ERROR, "Delivery address is required");
        }
        MemberAddressProto address = userClient.listMemberAddresses(userId).stream()
                .filter(item -> Objects.equals(item.getId(), addressId))
                .findFirst()
                .orElseThrow(() -> new BusinessException(ResponseStatus.NOT_FOUND,
                        "Delivery address does not belong to the current user"));
        if (address.getName() == null || address.getName().isBlank()
                || address.getPhoneNumber() == null || address.getPhoneNumber().isBlank()) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR, "Delivery address recipient details are incomplete");
        }
        return address;
    }

    private void releaseInventoryQuietly(Long orderId, String reason) {
        try {
            inventoryClient.releaseInventoryByOrderId(orderId, reason);
        } catch (Exception e) {
            log.error("Failed to release inventory for order {}: {}", orderId, e.getMessage(), e);
        }
    }

    private OrderEventPublisher.OrderItemCreate toEventItem(OrderItemDO item) {
        return new OrderEventPublisher.OrderItemCreate(
                item.getProductId(), item.getProductName(), item.getSkuId(),
                item.getQuantity(), item.getUnitPrice(), item.getImageUrl());
    }

    private ProductSnapshot resolveProductSnapshot(OrderItemCreate item) {
        if (item.getQuantity() == null || item.getQuantity() <= 0) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR, "Item quantity must be positive");
        }
        ProductDetailProto product = queryProductSnapshot(item);
        if (product == null) {
            throw new BusinessException(ResponseStatus.PRODUCT_NOT_FOUND,
                    "Product not found for item productId=" + item.getProductId() + ", skuId=" + item.getSkuId());
        }
        if (item.getProductId() != null && item.getProductId() > 0
                && product.getId() != item.getProductId()) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR, "SKU does not belong to the requested product");
        }
        if (item.getSkuId() != null && item.getSkuId() > 0
                && product.getSkuId() != item.getSkuId()) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR, "SKU ID does not match the selected product SKU");
        }
        if (product.getSkuId() <= 0 || product.getPrice() <= 0.0) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR, "Product SKU is not available for sale");
        }
        return new ProductSnapshot(product.getId(), product.getName(), product.getPic(),
                product.getSkuId(), BigDecimal.valueOf(product.getPrice()));
    }

    private ProductDetailProto queryProductSnapshot(OrderItemCreate item) {
        if (item.getSkuCode() != null && !item.getSkuCode().isBlank()) {
            GetProductBySkuResponse bySku = productService.getProductBySku(
                    GetProductBySkuRequest.newBuilder().setSku(item.getSkuCode()).build());
            return bySku != null && bySku.hasProduct() ? bySku.getProduct() : null;
        }
        if (item.getSkuId() != null && item.getSkuId() > 0) {
            GetProductBySkuResponse bySku = productService.getProductBySkuId(
                    GetProductBySkuIdRequest.newBuilder().setSkuId(item.getSkuId()).build());
            return bySku != null && bySku.hasProduct() ? bySku.getProduct() : null;
        }
        if (item.getProductId() != null && item.getProductId() > 0) {
            GetProductDetailResponse detail = productService.getProductDetail(
                    GetProductDetailRequest.newBuilder().setProductId(item.getProductId()).build());
            if (detail != null && detail.hasProduct()) {
                return detail.getProduct();
            }
        }
        return null;
    }

    private static final class ProductSnapshot {
        private final Long productId;
        private final String productName;
        private final String imageUrl;
        private final Long skuId;
        private final BigDecimal unitPrice;

        ProductSnapshot(Long productId, String productName, String imageUrl, Long skuId, BigDecimal unitPrice) {
            this.productId = productId;
            this.productName = productName;
            this.imageUrl = imageUrl;
            this.skuId = skuId;
            this.unitPrice = unitPrice;
        }
    }

    public Optional<OrderWithItems> getOrderDetail(Long orderId, Long userId) {
        OrderDO order = orderMapper.selectById(orderId);
        if (order == null || (userId != null && !order.getUserId().equals(userId))) {
            return Optional.empty();
        }
        List<OrderItemDO> items = orderItemMapper.selectList(new LambdaQueryWrapper<OrderItemDO>()
                .eq(OrderItemDO::getOrderId, orderId));
        OrderWithItems detail = new OrderWithItems();
        detail.setOrder(order);
        detail.setItems(items);
        return Optional.of(detail);
    }

    public List<OrderWithItems> listOrderDetailsByUser(Long userId, int pageNum, int pageSize, Integer status) {
        int safePageNum = Math.max(1, pageNum);
        int safePageSize = Math.min(100, Math.max(1, pageSize));
        LambdaQueryWrapper<OrderDO> query = new LambdaQueryWrapper<OrderDO>()
                .eq(OrderDO::getUserId, userId)
                .and(wrapper -> wrapper.isNull(OrderDO::getDeleteStatus).or().ne(OrderDO::getDeleteStatus, 1));

        if (status != null) {
            switch (status) {
                case 0 -> query.in(OrderDO::getOrderStatus, "CREATED", "PENDING_PAYMENT");
                case 1 -> query.eq(OrderDO::getOrderStatus, "PAID");
                case 2 -> query.eq(OrderDO::getOrderStatus, "SHIPPED");
                case 3 -> query.in(OrderDO::getOrderStatus, "DELIVERED", "COMPLETED");
                case 4 -> query.eq(OrderDO::getOrderStatus, "REFUNDING");
                default -> throw new BusinessException(ResponseStatus.PARAM_ERROR, "Unsupported order status");
            }
        }

        List<OrderDO> orders = orderMapper.selectList(query
                .orderByDesc(OrderDO::getCreatedAt)
                .last("limit " + safePageSize + " offset " + (safePageNum - 1) * safePageSize));
        if (orders.isEmpty()) {
            return List.of();
        }

        List<Long> orderIds = orders.stream().map(OrderDO::getId).toList();
        java.util.Map<Long, List<OrderItemDO>> itemsByOrder = orderItemMapper.selectList(
                        new LambdaQueryWrapper<OrderItemDO>().in(OrderItemDO::getOrderId, orderIds))
                .stream()
                .collect(Collectors.groupingBy(OrderItemDO::getOrderId));

        return orders.stream().map(order -> {
            OrderWithItems detail = new OrderWithItems();
            detail.setOrder(order);
            detail.setItems(itemsByOrder.getOrDefault(order.getId(), List.of()));
            return detail;
        }).toList();
    }

    @Transactional
    public boolean cancelOrder(Long orderId, Long userId) {
        OrderDO order = orderMapper.selectById(orderId);
        if (order == null || !order.getUserId().equals(userId)) {
            return false;
        }
        if ("CANCELED".equals(order.getOrderStatus()) || "CLOSED".equals(order.getOrderStatus())) {
            return true;
        }
        if (!"CREATED".equals(order.getOrderStatus())
                && !"PENDING_PAYMENT".equals(order.getOrderStatus())) {
            return false;
        }
        order.setOrderStatus("CANCELED");
        boolean updated = orderMapper.updateById(order) > 0;
        if (updated) {
            releaseInventoryQuietly(orderId, "Order canceled");
        }
        return updated;
    }

    @Transactional
    public boolean deleteOrder(Long orderId, Long userId) {
        OrderDO order = orderMapper.selectById(orderId);
        if (order == null || !order.getUserId().equals(userId)) {
            return false;
        }
        // 閫昏緫鍒犻櫎
        order.setDeleteStatus(1);
        return orderMapper.updateById(order) > 0;
    }

    @Transactional
    public boolean paySuccess(Long orderId, Integer payType) {
        OrderDO order = orderMapper.selectById(orderId);
        if (order == null) {
            return false;
        }
        order.setOrderStatus("PAID");
        order.setPaymentTime(LocalDateTime.now());
        order.setPaymentType(payType);
        return orderMapper.updateById(order) > 0;
    }

    public ConfirmOrderResult generateConfirmOrder(Long userId, List<Long> cartIds) {
        return generateConfirmOrder(userId, cartIds, null, null);
    }

    /**
     * Build the checkout preview for the selected cart items using the same
     * server-side pricing and discount rules as {@link #createOrder}, so the
     * confirmed amount always equals the amount stored on the order.
     */
    public ConfirmOrderResult generateConfirmOrder(Long userId, List<Long> cartIds, Long couponId,
            Integer useIntegration) {
        if (userId == null) {
            throw new BusinessException(ResponseStatus.PARAM_MISSING_ERROR, "Missing userId");
        }
        List<CartItemDTO> cartItems = cartService.list(userId);
        if (cartIds != null && !cartIds.isEmpty()) {
            Set<Long> wanted = new HashSet<>(cartIds);
            cartItems = cartItems.stream()
                    .filter(item -> wanted.contains(item.getId()))
                    .collect(Collectors.toList());
        }
        if (cartItems == null || cartItems.isEmpty()) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR, "No cart items selected for checkout");
        }

        List<ConfirmOrderItem> items = new ArrayList<>();
        BigDecimal subtotal = BigDecimal.ZERO;
        for (CartItemDTO cartItem : cartItems) {
            Integer quantity = cartItem.getQuantity();
            if (quantity == null || quantity <= 0) {
                throw new BusinessException(ResponseStatus.PARAM_ERROR, "Invalid cart item quantity");
            }
            Long stockKey = cartItem.getProductSkuId() != null ? cartItem.getProductSkuId()
                    : cartItem.getProductId();
            assertStockAvailable(stockKey, quantity);

            OrderItemCreate probe = new OrderItemCreate();
            probe.setProductId(cartItem.getProductId());
            probe.setSkuId(cartItem.getProductSkuId());
            probe.setQuantity(quantity);
            PricedItem priced = priceLine(probe);
            ConfirmOrderItem item = new ConfirmOrderItem();
            item.setCartItemId(cartItem.getId());
            item.setProductId(priced.productId);
            item.setSkuId(priced.skuId);
            item.setProductName(priced.productName);
            item.setImageUrl(priced.imageUrl);
            item.setQuantity(priced.quantity);
            item.setUnitPrice(priced.unitPrice);
            item.setTotalPrice(priced.lineTotal);
            item.setPriceChanged(cartItem.getPrice() != null
                    && cartItem.getPrice().compareTo(priced.unitPrice) != 0);
            items.add(item);
            subtotal = subtotal.add(priced.lineTotal);
        }

        Discounts discounts = applyDiscounts(userId, subtotal, couponId, useIntegration);
        List<ConfirmAddress> addresses = userClient.listMemberAddresses(userId).stream()
                .map(this::toConfirmAddress)
                .collect(Collectors.toList());
        List<Coupon> coupons = couponQueryService.listByOwner(userId, CouponStatus.UNUSED.getCode());
        Integer integration = userClient.getUserIntegration(userId);

        ConfirmOrderResult result = new ConfirmOrderResult();
        result.setCartPromotionItemList(items);
        result.setMemberReceiveAddressList(addresses);
        result.setMemberCouponList(coupons);
        result.setMemberIntegration(integration);
        CalcAmount calc = new CalcAmount();
        calc.setTotalAmount(subtotal);
        calc.setPromotionAmount(discounts.couponDiscount);
        calc.setIntegrationAmount(discounts.pointsDiscount);
        calc.setFreightAmount(BigDecimal.ZERO);
        calc.setPayAmount(discounts.payAmount);
        result.setCalcAmount(calc);
        return result;
    }

    /**
     * Resolve the authoritative price of a single line from the product service.
     * Cart-supplied prices are never trusted.
     */
    private PricedItem priceLine(OrderItemCreate request) {
        return priceLine(request, null);
    }

    private PricedItem priceLine(OrderItemCreate request, BigDecimal trustedUnitPrice) {
        ProductSnapshot snapshot = resolveProductSnapshot(request);
        BigDecimal unitPrice = trustedUnitPrice == null ? snapshot.unitPrice : trustedUnitPrice;
        BigDecimal lineTotal = unitPrice.multiply(BigDecimal.valueOf(request.getQuantity()));
        return new PricedItem(snapshot.productId, snapshot.productName, snapshot.imageUrl,
                snapshot.skuId, request.getQuantity(), unitPrice, lineTotal);
    }

    private Discounts applyDiscounts(Long userId, BigDecimal subtotal, Long couponId, Integer useIntegration) {
        Coupon coupon = null;
        BigDecimal couponDiscount = BigDecimal.ZERO;
        if (couponId != null) {
            coupon = couponQueryService.listByOwner(userId, CouponStatus.UNUSED.getCode()).stream()
                    .filter(c -> Objects.equals(c.getId(), couponId))
                    .findFirst()
                    .orElseThrow(() -> new BusinessException(ResponseStatus.NOT_FOUND,
                            "Coupon not found, not owned by the user or already used"));
            couponDiscount = validateAndComputeCouponDiscount(coupon, subtotal);
        }
        BigDecimal afterCoupon = subtotal.subtract(couponDiscount).max(BigDecimal.ZERO);
        BigDecimal pointsDiscount = resolvePointsDiscount(userId, useIntegration, afterCoupon);
        BigDecimal payAmount = afterCoupon.subtract(pointsDiscount).max(BigDecimal.ZERO);
        return new Discounts(coupon, couponDiscount, pointsDiscount, payAmount);
    }

    private BigDecimal validateAndComputeCouponDiscount(Coupon coupon, BigDecimal subtotal) {
        CouponType type = couponQueryService.getCouponType(coupon.getCouponTypeId());
        if (type == null) {
            throw new BusinessException(ResponseStatus.NOT_FOUND, "Coupon type not found");
        }
        if (!Boolean.TRUE.equals(type.getIsEnabled())) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR, "Coupon is disabled");
        }
        LocalDateTime now = LocalDateTime.now();
        if (type.getStartTime() != null && type.getStartTime().isAfter(now)) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR, "Coupon is not yet valid");
        }
        if (type.getEndTime() != null && type.getEndTime().isBefore(now)) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR, "Coupon has expired");
        }
        if (type.getMinimumOrderAmount() != null && subtotal.compareTo(type.getMinimumOrderAmount()) < 0) {
            throw new BusinessException(ResponseStatus.PARAM_ERROR,
                    "Order amount does not meet the coupon minimum of " + type.getMinimumOrderAmount());
        }
        BigDecimal discount = type.getDiscountAmount() != null ? type.getDiscountAmount() : BigDecimal.ZERO;
        return discount.min(subtotal);
    }

    private BigDecimal resolvePointsDiscount(Long userId, Integer useIntegration, BigDecimal ceiling) {
        if (useIntegration == null || useIntegration <= 0) {
            return BigDecimal.ZERO;
        }
        if (pointsPerCurrencyUnit <= 0 || ceiling.compareTo(BigDecimal.ZERO) <= 0) {
            return BigDecimal.ZERO;
        }
        Integer balance = userClient.getUserIntegration(userId);
        if (balance == null) {
            throw new BusinessException(ResponseStatus.SYSTEM_ERROR, "Failed to verify membership points");
        }
        if (balance < useIntegration) {
            throw new BusinessException(ResponseStatus.PAYMENT_INSUFFICIENT_BALANCE,
                    "Insufficient membership points: requested " + useIntegration + ", available " + balance);
        }
        BigDecimal discount = BigDecimal.valueOf(useIntegration)
                .divide(BigDecimal.valueOf(pointsPerCurrencyUnit), 2, RoundingMode.DOWN);
        return discount.min(ceiling);
    }

    private void assertStockAvailable(Long productId, Integer quantity) {
        if (productId == null || productId <= 0) {
            return;
        }
        Integer available = inventoryClient.getAvailableQuantity(productId, defaultWarehouseCode);
        if (available != null && available < quantity) {
            throw new BusinessException(ResponseStatus.ORDER_CREATE_FAILED,
                    "Insufficient inventory for product " + productId
                            + ": required " + quantity + ", available " + available);
        }
    }

    private ConfirmAddress toConfirmAddress(MemberAddressProto address) {
        ConfirmAddress confirm = new ConfirmAddress();
        confirm.setId(address.getId());
        confirm.setName(address.getName());
        confirm.setPhoneNumber(address.getPhoneNumber());
        confirm.setDefaultStatus(address.getDefaultStatus());
        confirm.setPostCode(address.getPostCode());
        confirm.setProvince(address.getProvince());
        confirm.setCity(address.getCity());
        confirm.setRegion(address.getRegion());
        confirm.setDetailAddress(address.getDetailAddress());
        if (address.hasLatitude() && address.hasLongitude()) {
            confirm.setLatitude(address.getLatitude());
            confirm.setLongitude(address.getLongitude());
        }
        return confirm;
    }

    private static final class PricedItem {
        private final Long productId;
        private final String productName;
        private final String imageUrl;
        private final Long skuId;
        private final Integer quantity;
        private final BigDecimal unitPrice;
        private final BigDecimal lineTotal;

        PricedItem(Long productId, String productName, String imageUrl, Long skuId,
                Integer quantity, BigDecimal unitPrice, BigDecimal lineTotal) {
            this.productId = productId;
            this.productName = productName;
            this.imageUrl = imageUrl;
            this.skuId = skuId;
            this.quantity = quantity;
            this.unitPrice = unitPrice;
            this.lineTotal = lineTotal;
        }
    }

    private static final class Discounts {
        private final Coupon coupon;
        private final BigDecimal couponDiscount;
        private final BigDecimal pointsDiscount;
        private final BigDecimal payAmount;

        Discounts(Coupon coupon, BigDecimal couponDiscount, BigDecimal pointsDiscount, BigDecimal payAmount) {
            this.coupon = coupon;
            this.couponDiscount = couponDiscount;
            this.pointsDiscount = pointsDiscount;
            this.payAmount = payAmount;
        }
    }

    @Data
    public static class ConfirmOrderResult {
        private List<ConfirmOrderItem> cartPromotionItemList;
        private List<ConfirmAddress> memberReceiveAddressList;
        private List<Coupon> memberCouponList;
        private Integer memberIntegration;
        private CalcAmount calcAmount;
    }

    @Data
    public static class ConfirmOrderItem {
        private Long cartItemId;
        private Long productId;
        private Long skuId;
        private String productName;
        private String imageUrl;
        private Integer quantity;
        private BigDecimal unitPrice;
        private BigDecimal totalPrice;
        private boolean priceChanged;
    }

    @Data
    public static class ConfirmAddress {
        private Long id;
        private String name;
        private String phoneNumber;
        private boolean defaultStatus;
        private String postCode;
        private String province;
        private String city;
        private String region;
        private String detailAddress;
        private Double latitude;
        private Double longitude;
    }

    @Data
    public static class CalcAmount {
        private BigDecimal totalAmount = BigDecimal.ZERO;
        private BigDecimal freightAmount = BigDecimal.ZERO;
        private BigDecimal promotionAmount = BigDecimal.ZERO;
        private BigDecimal integrationAmount = BigDecimal.ZERO;
        private BigDecimal payAmount = BigDecimal.ZERO;
    }

    @Transactional
    public boolean confirmReceive(Long orderId, Long userId) {
        OrderDO order = orderMapper.selectById(orderId);
        if (order == null || !order.getUserId().equals(userId)) {
            return false;
        }
        order.setOrderStatus("COMPLETED");
        boolean updated = orderMapper.updateById(order) > 0;
        if (updated) {
            LocalDateTime confirmAt = LocalDateTime.now();
            LocalDateTime returnDeadlineAt = confirmAt.plusDays(returnWindowDays);
            LocalDateTime availableAt = returnDeadlineAt.plusDays(1);
            commissionSettlementPort.calculate(orderId, userId, order.getOrderAmount(), availableAt);
            
            grantIntegrationAndGrowth(order);
        }
        return updated;
    }

    private void grantIntegrationAndGrowth(OrderDO order) {
        if (order == null || order.getOrderAmount() == null) {
            return;
        }
        
        int integrationRate = 1;
        int growthRate = 1;
        
        int integrationToGrant = order.getOrderAmount().intValue() * integrationRate;
        int growthToGrant = order.getOrderAmount().intValue() * growthRate;
        
        if (integrationToGrant > 0) {
            Integer currentIntegration = userClient.addIntegration(
                    order.getUserId(), 
                    integrationToGrant, 
                    order.getId(), 
                    "Order completion reward points"
            );
            if (currentIntegration != null) {
                log.info("Order completion points reward - orderId: {}, userId: {}, integration: {}, current: {}", 
                        order.getId(), order.getUserId(), integrationToGrant, currentIntegration);
            }
        }
        
        if (growthToGrant > 0) {
            Integer currentGrowth = userClient.addGrowth(
                    order.getUserId(), 
                    growthToGrant, 
                    order.getId(), 
                    "Order completion reward growth"
            );
            if (currentGrowth != null) {
                log.info("Order completion growth reward - orderId: {}, userId: {}, growth: {}, current: {}", 
                        order.getId(), order.getUserId(), growthToGrant, currentGrowth);
            }
        }
    }

    @Transactional
    public boolean refundOrder(Long orderId, Long userId) {
        return refundOrder(orderId, userId, reason == null || reason.isBlank() ? "Order refund" : reason.trim());
    }

    @Transactional
    public boolean refundOrder(Long orderId, Long userId, String reason) {
        OrderDO order = orderMapper.selectById(orderId);
        if (order == null || !Objects.equals(order.getUserId(), userId)) {
            return false;
        }
        if ("REFUNDED".equals(order.getOrderStatus())) {
            // Idempotent: an already refunded order is treated as success.
            return true;
        }
        String previousStatus = order.getOrderStatus();
        if (!"PAID".equals(previousStatus) && !"COMPLETED".equals(previousStatus)) {
            // Unpaid / cancelled / failed orders cannot be refunded.
            return false;
        }

        // Claim the refund: only one concurrent caller may move the order into REFUNDING.
        int claimed = orderMapper.update(null, new LambdaUpdateWrapper<OrderDO>()
                .eq(OrderDO::getId, orderId)
                .in(OrderDO::getOrderStatus, "PAID", "COMPLETED")
                .set(OrderDO::getOrderStatus, "REFUNDING")
                .set(OrderDO::getLegacyStatus, OrderDO.toLegacyStatus("REFUNDING")));
        if (claimed == 0) {
            OrderDO latest = orderMapper.selectById(orderId);
            return latest != null && "REFUNDED".equals(latest.getOrderStatus());
        }

        boolean channelRefunded;
        try {
            channelRefunded = paymentRefundPort.refund(orderId, order.getOrderNo(), order.getOrderAmount(),
                    "User requested refund");
        } catch (RuntimeException e) {
            releaseRefundClaim(orderId, previousStatus);
            throw e;
        }
        if (!channelRefunded) {
            // The channel rejected the refund: restore the order so it can be retried.
            releaseRefundClaim(orderId, previousStatus);
            log.warn("Payment channel rejected refund for orderId: {}", orderId);
            return false;
        }

        int updated = orderMapper.update(null, new LambdaUpdateWrapper<OrderDO>()
                .eq(OrderDO::getId, orderId)
                .eq(OrderDO::getOrderStatus, "REFUNDING")
                .set(OrderDO::getOrderStatus, "REFUNDED")
                .set(OrderDO::getLegacyStatus, OrderDO.toLegacyStatus("REFUNDED")));
        if (updated > 0) {
            try {
                commissionSettlementPort.cancel(orderId);
            } catch (Exception e) {
                log.warn("commission cancel failed after refund: {}", e.getMessage());
            }
            return true;
        }
        log.error("Channel refund succeeded but order status update failed for orderId: {}", orderId);
        return false;
    }

    private void releaseRefundClaim(Long orderId, String previousStatus) {
        orderMapper.update(null, new LambdaUpdateWrapper<OrderDO>()
                .eq(OrderDO::getId, orderId)
                .eq(OrderDO::getOrderStatus, "REFUNDING")
                .set(OrderDO::getOrderStatus, previousStatus)
                .set(OrderDO::getLegacyStatus, OrderDO.toLegacyStatus(previousStatus)));
    }

    /**
     * Auto cancel timeout orders
     * Query orders that timeout without payment (status CREATED), update status to CANCELED
     * 
     * @param timeoutMinutes timeout in minutes
     * @return number of orders canceled
     */
    @Transactional
    public int cancelTimeOutOrder(int timeoutMinutes) {
        // Query orders that timeout without payment
        LocalDateTime timeoutTime = LocalDateTime.now().minusMinutes(timeoutMinutes);
        List<OrderDO> timeoutOrders = orderMapper.selectList(
                new LambdaQueryWrapper<OrderDO>()
                        .eq(OrderDO::getOrderStatus, "CREATED")
                        .lt(OrderDO::getCreatedAt, timeoutTime)
        );

        if (timeoutOrders.isEmpty()) {
            return 0;
        }

        // Batch update order status to CANCELED
        List<Long> orderIds = timeoutOrders.stream()
                .map(OrderDO::getId)
                .collect(Collectors.toList());

        for (OrderDO order : timeoutOrders) {
            order.setOrderStatus("CANCELED");
            orderMapper.updateById(order);
            // Execute order cancellation compensation
            processOrderCancellationCompensation(order);
        }

        return timeoutOrders.size();
    }

    /**
     * Handle order cancellation compensation
     * Include: release inventory lock, return coupon, return points
     * 
     * @param order canceled order
     */
    private void processOrderCancellationCompensation(OrderDO order) {
        log.info("Start processing order cancellation compensation - orderId: {}, orderNo: {}", order.getId(), order.getOrderNo());
        
        try {
            // 1. Release inventory lock - release inventory reserved by order
            // Release all reserved inventory for this order by order ID
            boolean inventoryReleased = inventoryClient.releaseInventoryByOrderId(
                    order.getId(), "Order cancellation inventory release");
            if (inventoryReleased) {
                log.info("Order inventory released successfully - orderId: {}", order.getId());
            } else {
                log.warn("Order inventory release failed - orderId: {}", order.getId());
            }
            
            // 2. Return coupon
            if (order.getCouponId() != null) {
                boolean couponReturned = promotionClient.returnCoupon(
                        order.getUserId(), order.getCouponId(), order.getId());
                if (couponReturned) {
                    log.info("Coupon returned successfully - userId: {}, couponId: {}, orderId: {}", 
                            order.getUserId(), order.getCouponId(), order.getId());
                } else {
                    log.warn("Coupon return failed - userId: {}, couponId: {}, orderId: {}", 
                            order.getUserId(), order.getCouponId(), order.getId());
                }
            } else {
                log.debug("Order did not use coupon, skip coupon return - orderId: {}", order.getId());
            }
            
            // 3. Return points
            if (order.getUseIntegration() != null && order.getUseIntegration() > 0) {
                Integer currentIntegration = userClient.returnIntegration(
                        order.getUserId(), order.getUseIntegration(), order.getId());
                if (currentIntegration != null) {
                    log.info("Points returned successfully - userId: {}, orderId: {}, returned points: {}, current points: {}", 
                            order.getUserId(), order.getId(), order.getUseIntegration(), currentIntegration);
                } else {
                    log.warn("Points return failed - userId: {}, orderId: {}, points: {}", 
                            order.getUserId(), order.getId(), order.getUseIntegration());
                }
            } else {
                log.debug("Order did not use points, skip points return - orderId: {}", order.getId());
            }
            
            log.info("Order cancellation compensation completed - orderId: {}", order.getId());
        } catch (Exception e) {
            log.error("Order cancellation compensation failed - orderId: {}, error: {}", order.getId(), e.getMessage(), e);
        }
    }

    @Data
    @io.swagger.v3.oas.annotations.media.Schema(description = "璁㈠崟鍟嗗搧鍒涘缓")
    public static class OrderItemCreate {
        @io.swagger.v3.oas.annotations.media.Schema(description = "鍟嗗搧ID")
        private Long productId;
        @io.swagger.v3.oas.annotations.media.Schema(description = "鍟嗗搧鍚嶇О")
        private String productName;
        @io.swagger.v3.oas.annotations.media.Schema(description = "SKU ID")
        private Long skuId;
        private String skuCode;
        @io.swagger.v3.oas.annotations.media.Schema(description = "鏁伴噺")
        private Integer quantity;
        @io.swagger.v3.oas.annotations.media.Schema(description = "鍗曚环")
        private BigDecimal unitPrice;
        @io.swagger.v3.oas.annotations.media.Schema(description = "鍥剧墖URL")
        private String imageUrl;
    }

    @Data
    @io.swagger.v3.oas.annotations.media.Schema(description = "鍒涘缓璁㈠崟璇锋眰")
    public static class OrderCreateRequest {
        @io.swagger.v3.oas.annotations.media.Schema(description = "澶囨敞")
        private String remark;
        @io.swagger.v3.oas.annotations.media.Schema(description = "鍟嗗搧鍒楄〃")
        private List<OrderItemCreate> items;
        @io.swagger.v3.oas.annotations.media.Schema(description = "鏀惰揣鍦板潃ID")
        private Long memberReceiveAddressId;
        @io.swagger.v3.oas.annotations.media.Schema(description = "浼樻儬鍒窱D")
        private Long couponId;
        @io.swagger.v3.oas.annotations.media.Schema(description = "浣跨敤绉垎鏁伴噺")
        private Integer useIntegration;
    }

    @Data
    @io.swagger.v3.oas.annotations.media.Schema(description = "璁㈠崟璇︽儏(鍚晢鍝?")
    public static class OrderWithItems {
        @io.swagger.v3.oas.annotations.media.Schema(description = "璁㈠崟")
        private OrderDO order;
        @io.swagger.v3.oas.annotations.media.Schema(description = "鍟嗗搧鍒楄〃")
        private List<OrderItemDO> items;

        public BigDecimal getTotalPrice() {
            if (items == null) return BigDecimal.ZERO;
            return items.stream()
                    .map(item -> item.getTotalPrice() == null ? BigDecimal.ZERO : item.getTotalPrice())
                    .reduce(BigDecimal.ZERO, BigDecimal::add);
        }
    }
}

