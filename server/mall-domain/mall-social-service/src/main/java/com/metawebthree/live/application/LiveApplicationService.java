package com.metawebthree.live.application;

import com.metawebthree.live.domain.model.*;
import com.metawebthree.live.domain.repository.*;
import com.metawebthree.live.domain.ports.OrderPort;
import com.metawebthree.live.domain.ports.ProductPort;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.transaction.annotation.Transactional;

import java.math.BigDecimal;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.List;
import java.util.Map;
import java.util.Comparator;

@Service
public class LiveApplicationService {

    private static final Logger logger = LoggerFactory.getLogger(LiveApplicationService.class);

    private final AnchorRepository anchorRepository;
    private final LiveRoomRepository liveRoomRepository;
    private final LiveProductRepository liveProductRepository;
    private final LiveCommentRepository liveCommentRepository;
    private final LiveOrderRepository liveOrderRepository;
    private final OrderPort orderPort;
    private final ProductPort productPort;

    public LiveApplicationService(
            AnchorRepository anchorRepository,
            LiveRoomRepository liveRoomRepository,
            LiveProductRepository liveProductRepository,
            LiveCommentRepository liveCommentRepository,
            LiveOrderRepository liveOrderRepository,
            OrderPort orderPort,
            ProductPort productPort) {
        this.anchorRepository = anchorRepository;
        this.liveRoomRepository = liveRoomRepository;
        this.liveProductRepository = liveProductRepository;
        this.liveCommentRepository = liveCommentRepository;
        this.liveOrderRepository = liveOrderRepository;
        this.orderPort = orderPort;
        this.productPort = productPort;
    }

    public Anchor createAnchor(Long userId, String anchorName, String avatar, String description) {
        Anchor anchor = new Anchor();
        anchor.setUserId(userId);
        anchor.setAnchorName(anchorName);
        anchor.setAvatar(avatar);
        anchor.setDescription(description);
        anchor.setFollowerCount(0);
        anchor.setStatus(1);
        anchor.setCreateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        anchor.setUpdateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        
        Anchor saved = anchorRepository.save(anchor);
        logger.info("Anchor created: {}", saved.getId());
        return saved;
    }

    public LiveRoom startLiveRoom(Long userId, Long anchorId, String roomName, String coverImage, String description) {
        Anchor anchor = validateAnchor(anchorId, userId);
        LiveRoom room = buildLiveRoom(anchorId, roomName, coverImage, description);
        LiveRoom saved = liveRoomRepository.save(room);
        logger.info("Live room started: {} by anchor: {}", saved.getId(), anchorId);
        return saved;
    }

    private Anchor validateAnchor(Long anchorId, Long userId) {
        Anchor anchor = anchorRepository.findById(anchorId);
        if (anchor == null || !java.util.Objects.equals(anchor.getUserId(), userId)) {
            throw new IllegalArgumentException("Anchor does not belong to the current user");
        }
        return anchor;
    }

    private LiveRoom buildLiveRoom(Long anchorId, String roomName, String coverImage, String description) {
        LiveRoom room = new LiveRoom();
        room.setAnchorId(anchorId);
        room.setRoomName(roomName);
        room.setCoverImage(coverImage);
        room.setDescription(description);
        room.setViewerCount(0);
        room.setStatus(1);
        room.setStartTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        room.setCreateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        room.setUpdateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        return room;
    }

    public LiveRoom endLiveRoom(Long userId, Long roomId) {
        LiveRoom room = liveRoomRepository.findById(roomId);
        if (room == null || !isRoomOwnedBy(room, userId)) {
            throw new IllegalArgumentException("Live room does not belong to the current user");
        }

        room.setStatus(2);
        room.setEndTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        room.setUpdateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        
        LiveRoom saved = liveRoomRepository.save(room);
        logger.info("Live room ended: {}", roomId);
        return saved;
    }

    public LiveProduct attachProduct(Long userId, Long roomId, Long productId, Long price, Long discountPrice, Integer stock) {
        LiveRoom room = liveRoomRepository.findById(roomId);
        if (room == null || !Integer.valueOf(1).equals(room.getStatus()) || !isRoomOwnedBy(room, userId)) {
            throw new IllegalArgumentException("Live room is not active or does not belong to the current user");
        }
        if (price == null || price <= 0 || discountPrice == null || discountPrice <= 0
                || discountPrice > price || stock == null || stock <= 0) {
            throw new IllegalArgumentException("Invalid live promotion price or stock");
        }
        var catalogProduct = productPort.getProductById(productId);
        if (catalogProduct.getId() != productId || catalogProduct.getSkuId() <= 0
                || BigDecimal.valueOf(price, 2).compareTo(BigDecimal.valueOf(catalogProduct.getPrice())) > 0) {
            throw new IllegalArgumentException("Catalog product or promotion price is invalid");
        }
        LiveProduct product = buildLiveProduct(roomId, productId, catalogProduct.getSkuId(),
                catalogProduct.getSku(), catalogProduct.getName(), catalogProduct.getPic(),
                price, discountPrice, stock);
        LiveProduct saved = liveProductRepository.save(product);
        logger.info("Product attached to room: {} product: {}", roomId, productId);
        return saved;
    }

    private boolean isRoomOwnedBy(LiveRoom room, Long userId) {
        Anchor anchor = anchorRepository.findById(room.getAnchorId());
        return anchor != null && java.util.Objects.equals(anchor.getUserId(), userId);
    }

    private LiveProduct buildLiveProduct(Long roomId, Long productId, Long skuId, String skuCode,
            String productName, String productImage, Long price, Long discountPrice, Integer stock) {
        LiveProduct product = new LiveProduct();
        product.setRoomId(roomId);
        product.setProductId(productId);
        product.setSkuId(skuId);
        product.setSkuCode(skuCode);
        product.setProductName(productName);
        product.setProductImage(productImage);
        product.setPrice(price);
        product.setDiscountPrice(discountPrice);
        product.setStock(stock);
        product.setStatus(1);
        product.setCreateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        product.setUpdateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        return product;
    }

    public LiveComment postComment(Long roomId, Long userId, String userName, String content) {
        LiveRoom room = liveRoomRepository.findById(roomId);
        if (room == null) {
            throw new IllegalArgumentException("Live room not found");
        }

        LiveComment comment = new LiveComment();
        comment.setRoomId(roomId);
        comment.setUserId(userId);
        comment.setUserName(userName);
        comment.setContent(content);
        comment.setType(1);
        comment.setCreateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        
        LiveComment saved = liveCommentRepository.save(comment);
        logger.info("Comment posted in room: {} by user: {}", roomId, userId);
        return saved;
    }

    @Transactional
    public LiveOrder createLiveOrder(Long roomId, Long liveProductId, Long userId,
            Long shippingAddressId, Integer quantity, String requestId) {
        if (userId == null || userId <= 0 || quantity == null || quantity <= 0
                || shippingAddressId == null || shippingAddressId <= 0
                || requestId == null || requestId.isBlank() || "null".equalsIgnoreCase(requestId)
                || requestId.length() > 128) {
            throw new IllegalArgumentException("User, quantity, shipping address and request ID are required");
        }
        LiveOrder existing = liveOrderRepository.findByUserIdAndRequestId(userId, requestId);
        if (existing != null) {
            if (!java.util.Objects.equals(existing.getRoomId(), roomId)
                    || !java.util.Objects.equals(existing.getLiveProductId(), liveProductId)
                    || !java.util.Objects.equals(existing.getQuantity(), quantity)
                    || !java.util.Objects.equals(existing.getShippingAddressId(), shippingAddressId)) {
                throw new IllegalArgumentException("Live order request ID was reused with different data");
            }
            return existing;
        }
        LiveRoom room = liveRoomRepository.findById(roomId);
        if (room == null || !Integer.valueOf(1).equals(room.getStatus())) {
            throw new IllegalArgumentException("Live room is not active");
        }
        LiveProduct product = validateAndGetProduct(roomId, liveProductId);
        var catalogProduct = productPort.getProductById(product.getProductId());
        if (catalogProduct.getSkuId() != product.getSkuId()
                || BigDecimal.valueOf(product.getDiscountPrice(), 2)
                        .compareTo(BigDecimal.valueOf(catalogProduct.getPrice())) > 0) {
            throw new IllegalStateException("Live promotion is no longer valid for the current catalog price");
        }
        if (!liveProductRepository.reservePromotionStock(product.getId(), quantity)) {
            throw new IllegalStateException("Live promotion stock is insufficient");
        }
        Long orderId = createExternalOrder(userId, product, quantity, roomId, shippingAddressId, requestId);
        try {
            LiveOrder order = buildLiveOrder(roomId, userId, quantity, orderId, product,
                    shippingAddressId, requestId);
            LiveOrder saved = liveOrderRepository.save(order);
            logger.info("Live order created: {} for user: {} in room: {}", saved.getId(), userId, roomId);
            return saved;
        } catch (RuntimeException error) {
            try {
                orderPort.cancelOrder(orderId);
            } catch (RuntimeException cancelError) {
                try {
                    orderPort.refundOrder(orderId, userId, "Live order persistence failed");
                } catch (RuntimeException refundError) {
                    cancelError.addSuppressed(refundError);
                    error.addSuppressed(cancelError);
                    logger.error("Unable to compensate live order {}", orderId, cancelError);
                }
            }
            throw error;
        }
    }


    @Transactional
    public LiveOrder cancelLiveOrder(Long userId, Long liveOrderId) {
        LiveOrder order = liveOrderRepository.findById(liveOrderId);
        if (order == null || !java.util.Objects.equals(order.getUserId(), userId)) {
            throw new IllegalArgumentException("Live order does not belong to the current user");
        }
        if (Integer.valueOf(2).equals(order.getStatus())) {
            return order;
        }
        if (!liveOrderRepository.claimCancellation(liveOrderId, userId)) {
            LiveOrder latest = liveOrderRepository.findById(liveOrderId);
            if (latest != null && (Integer.valueOf(2).equals(latest.getStatus())
                    || Integer.valueOf(3).equals(latest.getStatus())
                    || Integer.valueOf(4).equals(latest.getStatus()))) {
                return latest;
            }
            throw new IllegalStateException("Live order cancellation is already in progress");
        }
        try {
            cancelOrRefundLiveOrder(order, userId);
            if (!liveProductRepository.restorePromotionStock(order.getLiveProductId(), order.getQuantity())) {
                throw new IllegalStateException("Unable to restore live promotion stock");
            }
            order.setStatus(2);
        } catch (RuntimeException error) {
            order.setStatus(3);
            order.setCompensationAttempts((order.getCompensationAttempts() == null ? 0 : order.getCompensationAttempts()) + 1);
            order.setCompensationLastError(error.getMessage() == null ? error.getClass().getSimpleName()
                    : error.getMessage().substring(0, Math.min(error.getMessage().length(), 2000)));
            logger.error("Live order cancellation requires retry: {}", liveOrderId, error);
        }
        order.setUpdateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        return liveOrderRepository.save(order);
    }

    @Scheduled(fixedDelayString = "${promotion.compensation.retry-delay-ms:30000}")
    @Transactional
    public void retryPendingLiveOrderCompensations() {
        for (LiveOrder order : liveOrderRepository.findPendingCancellations()) {
            if (liveOrderRepository.claimPendingCancellation(order.getId())) {
                order.setStatus(4);
                processLiveOrderCompensation(order);
            }
        }
    }

    @Transactional
    public LiveOrder retryLiveOrderCompensation(Long liveOrderId) {
        LiveOrder order = liveOrderRepository.findById(liveOrderId);
        if (order == null) {
            throw new IllegalArgumentException("Live order not found");
        }
        if (Integer.valueOf(2).equals(order.getStatus())) {
            return order;
        }
        if (!liveOrderRepository.claimPendingCancellation(liveOrderId)) {
            throw new IllegalStateException("Live order is not awaiting compensation");
        }
        order.setStatus(4);
        return processLiveOrderCompensation(order);
    }

    public List<LiveOrder> getPendingLiveOrderCompensations() {
        return liveOrderRepository.findPendingCancellations();
    }

    private LiveOrder processLiveOrderCompensation(LiveOrder order) {
        try {
            cancelOrRefundLiveOrder(order, order.getUserId());
            if (!liveProductRepository.restorePromotionStock(order.getLiveProductId(), order.getQuantity())) {
                throw new IllegalStateException("Unable to restore live promotion stock");
            }
            order.setStatus(2);
            order.setCompensationLastError("");
        } catch (RuntimeException error) {
            order.setStatus(3);
            order.setCompensationAttempts((order.getCompensationAttempts() == null ? 0 : order.getCompensationAttempts()) + 1);
            order.setCompensationLastError(error.getMessage() == null ? error.getClass().getSimpleName()
                    : error.getMessage().substring(0, Math.min(error.getMessage().length(), 2000)));
            logger.error("Live order compensation failed: {}", order.getId(), error);
        }
        order.setUpdateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        return liveOrderRepository.save(order);
    }

    private void cancelOrRefundLiveOrder(LiveOrder order, Long userId) {
        try {
            orderPort.cancelOrder(order.getOrderId());
        } catch (RuntimeException cancelError) {
            orderPort.refundOrder(order.getOrderId(), userId, "Live promotional order cancelled");
        }
    }

    private LiveProduct validateAndGetProduct(Long roomId, Long productId) {
        LiveProduct product = liveProductRepository.findById(productId);
        if (product == null || !java.util.Objects.equals(product.getRoomId(), roomId)
                || !Integer.valueOf(1).equals(product.getStatus())
                || product.getSkuId() == null || product.getSkuId() <= 0) {
            throw new IllegalArgumentException("Live product is unavailable for this room");
        }
        return product;
    }

    private Long createExternalOrder(Long userId, LiveProduct product, Integer quantity,
            Long roomId, Long shippingAddressId, String requestId) {
        return orderPort.createOrder(userId, product.getProductId(), product.getSkuId(),
                product.getSkuCode(), quantity, shippingAddressId, product.getId(),
                BigDecimal.valueOf(product.getDiscountPrice(), 2),
                "LIVE:" + roomId + ":" + requestId);
    }

    private LiveOrder buildLiveOrder(Long roomId, Long userId, Integer quantity,
            Long orderId, LiveProduct product, Long shippingAddressId, String requestId) {
        LiveOrder order = new LiveOrder();
        order.setRoomId(roomId);
        order.setProductId(product.getProductId());
        order.setLiveProductId(product.getId());
        order.setUserId(userId);
        order.setOrderId(orderId);
        order.setShippingAddressId(shippingAddressId);
        order.setRequestId(requestId);
        order.setQuantity(quantity);
        order.setTotalAmount(Math.multiplyExact(product.getDiscountPrice(), quantity.longValue()));
        order.setStatus(1);
        order.setCreateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        order.setUpdateTime(LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
        return order;
    }

    public Anchor getAnchorById(Long id) {
        return anchorRepository.findById(id);
    }

    public Anchor getAnchorByUserId(Long userId) {
        return anchorRepository.findByUserId(userId);
    }

    public LiveRoom getLiveRoomById(Long id) {
        return liveRoomRepository.findById(id);
    }

    public Map<String, Object> getLiveRooms(Integer pageNum, Integer pageSize, Integer status, String roomName) {
        int currentPage = pageNum == null ? 1 : pageNum;
        int currentSize = pageSize == null ? 10 : pageSize;
        if (currentPage < 1 || currentSize < 1 || currentSize > 100) {
            throw new IllegalArgumentException("Invalid live room pagination");
        }
        if (status != null && status != 1 && status != 2) {
            throw new IllegalArgumentException("Invalid live room status");
        }

        String keyword = roomName == null ? "" : roomName.trim();
        List<LiveRoom> filtered = liveRoomRepository.findAll().stream()
                .filter(room -> status == null || status.equals(room.getStatus()))
                .filter(room -> keyword.isEmpty() || room.getRoomName() != null && room.getRoomName().contains(keyword))
                .sorted(Comparator.comparing(LiveRoom::getId, Comparator.nullsLast(Comparator.reverseOrder())))
                .toList();

        long offset = (long) (currentPage - 1) * currentSize;
        List<LiveRoom> data = offset >= filtered.size()
                ? List.of()
                : filtered.subList((int) offset, (int) Math.min(offset + currentSize, filtered.size()));
        return Map.of("data", data, "total", filtered.size());
    }


    public List<LiveRoom> getLiveRoomsByAnchorId(Long anchorId) {
        return liveRoomRepository.findByAnchorId(anchorId);
    }

    public List<LiveProduct> getLiveProductsByRoomId(Long roomId) {
        return liveProductRepository.findByRoomId(roomId);
    }

    public List<LiveComment> getLiveCommentsByRoomId(Long roomId) {
        return liveCommentRepository.findByRoomId(roomId);
    }

    public List<LiveOrder> getLiveOrdersByRoomId(Long userId, Long roomId) {
        LiveRoom room = liveRoomRepository.findById(roomId);
        if (room == null || !isRoomOwnedBy(room, userId)) {
            throw new IllegalArgumentException("Live room does not belong to the current user");
        }
        return liveOrderRepository.findByRoomId(roomId);
    }

    public List<LiveOrder> getLiveOrdersByUserId(Long userId) {
        return liveOrderRepository.findByUserId(userId);
    }
}